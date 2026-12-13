//! Invocation-time preparation permission of raw and compiled physical artifacts.
use std::sync::Arc;

use crate::Tensor;
use crate::ops::{Add, Matmul, shared::tests::test_support::bits};
use crate::plan::{
    Choice, CompileOptions, Executable, Fusion, MissReason, Producer,
    compile::tests::{runtime, spec},
    region::bind_nodes,
};
use crate::runtime::{CpuExecutionOptions, CpuPreparation, CpuThreading};

#[test]
fn held_plan_rechecks_cpu_preparation() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = runtime();
    runtime.enter(|| {
        let left = Tensor::ones(&[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
        left.eval().unwrap();
        right.eval().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let slots = [&left, &right].map(|input| builder.input(spec(input)).unwrap());
        let first = builder
            .operation(Matmul::new(false, false), &slots)
            .unwrap()[0];
        let second = builder
            .operation(Matmul::new(false, false), &slots)
            .unwrap()[0];
        let output = builder.operation(Add, &[first, second]).unwrap()[0];
        let source = builder.finish(&[output]).unwrap();

        let binding = bind_nodes(&source, vec![spec(&left), spec(&right)]).unwrap();
        let physical = crate::plan::layout::compile_physical(&runtime, binding.region(&source))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        let compiled = runtime.compile(&source, CompileOptions::new()).unwrap();

        assert_eq!(
            compiled.report().unwrap().variants()[0].producer(),
            Producer::PhysicalLayout
        );

        let expected = bits(&source.apply_unfused(&runtime, &[&left, &right]).unwrap()[0]);

        for artifact in [&physical, &compiled] {
            runtime.clear_packed_cache();
            check_run(artifact, [&left, &right], (&expected, 1));
        }

        let workers = runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client());
        let options = CpuExecutionOptions::new()
            .with_max_workers(2)
            .with_threading(CpuThreading::CallerOnly);

        runtime
            .reconfigure_cpu_execution(&options.clone().with_preparation(CpuPreparation::Disabled))
            .unwrap();

        assert_eq!(
            runtime
                .cpu_executor()
                .client_worker_limit(runtime.cpu_client()),
            workers
        );

        assert!(!physical.is_current(&runtime));
        assert!(!compiled.is_current(&runtime));

        let explanation = compiled.explain(&[&left, &right]).unwrap();
        assert_eq!(explanation.choice(), Choice::Fallback);
        assert_eq!(explanation.miss(), Some(MissReason::Stale));

        // Test both a resident pack and a cleared packed cache: neither permits preparation.
        for clear in [false, true] {
            if clear {
                runtime.clear_packed_cache();
            }
            for artifact in [&physical, &compiled] {
                check_run(artifact, [&left, &right], (&expected, 0));
            }
        }

        let cold = runtime.compile(&source, CompileOptions::new()).unwrap();
        assert!(!Arc::ptr_eq(&compiled, &cold));
        assert!(cold.report().unwrap().variants().is_empty());
        check_run(&cold, [&left, &right], (&expected, 0));

        let cached = runtime.compile(&source, CompileOptions::new()).unwrap();
        assert!(Arc::ptr_eq(&cold, &cached));

        runtime.reconfigure_cpu_execution(&options).unwrap();
        runtime.clear_packed_cache();
        check_run(&physical, [&left, &right], (&expected, 1));
    });
}

fn check_run(artifact: &Arc<Executable>, inputs: [&Tensor; 2], (expected, packs): (&[u32], usize)) {
    let runtime = inputs[0].value().runtime();
    runtime.clear_selected_paths();

    let output = artifact.run(runtime, &inputs).unwrap().remove(0);
    assert_eq!(bits(&output), expected);

    let paths = runtime.selected_paths();
    assert_eq!(
        paths
            .iter()
            .filter(|path| path.name == "physical_pack")
            .count(),
        packs
    );

    if packs == 0 {
        assert!(
            paths
                .iter()
                .all(|path| !matches!(path.name, "physical_resident" | "physical_producer"))
        );
    }
}
