//! Explicit Square row-team experiment; automatic physical selection stays serial.

use crate::kernel::DispatchMode;
use crate::plan::{compile::tests::spec, layout::tests::pair};
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn runtime(forced: bool) -> Runtime {
    Runtime::builder()
        .cpu_features(CpuFeatures::detect())
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_mode(if forced {
            DispatchMode::force_schedule(
                ("square_cpu_scalar", "1.0.0"),
                ("team2-scalar-cleanup", 2),
            )
        } else {
            DispatchMode::Automatic
        })
        .dispatch_trace_limit(128)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn inputs() -> (Tensor, Tensor) {
    // K terms sit two elements apart. Readers pack such a left operand on every ISA, so the
    // right operand they share is worth preparing once.
    let base = Tensor::from_iter(
        (0..131 * 258).map(|index| (index % 7) as f32 * 0.125 - 0.25),
        &[131, 258],
    )
    .unwrap();
    let layout = crate::tensor::Layout::with_offset_strides(&[131, 129], 0, &[1032, 8], 4).unwrap();
    let left = Tensor::from_value(crate::execution::Value::alias_layout(base.value(), layout));
    let right = Tensor::from_iter(
        (0..129 * 129).map(|index| (index % 5) as f32 * 0.25 - 0.5),
        &[129, 129],
    )
    .unwrap();
    (left, right)
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

pub(in super::super) fn check_odd_width_producer() {
    let mut incumbent = None;
    for forced in [false, true] {
        let runtime = runtime(forced);
        runtime.enter(|| {
            let (left, right) = inputs();
            left.eval().unwrap();
            right.eval().unwrap();

            let fusion = pair(&runtime, (&left, &right), true);
            let expected = fusion
                .apply_unfused(&runtime, &[&left, &right])
                .unwrap()
                .remove(0);
            let expected = bits(&expected);

            if let Some(incumbent) = &incumbent {
                assert_eq!(&expected, incumbent);
            } else {
                incumbent = Some(expected.clone());
            }

            let binding =
                crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
            let plan = super::super::compile_physical(&runtime, binding.region(&fusion))
                .unwrap()
                .unwrap();

            let schedule = plan.physical.as_ref().unwrap();
            let producer = &schedule.nodes[0];
            assert_eq!(producer.configuration.workers(), if forced { 2 } else { 1 });
            let representation = schedule.representations[2].as_ref().unwrap();
            assert_eq!(
                representation.preparation,
                super::super::Preparation::Producer
            );
            assert_eq!(representation.spec.shape(), &[129, 129]);
            assert_eq!(representation.bytes, 129 * 576);

            let artifact = plan.into_executable(&runtime).unwrap();

            for _ in 0..2 {
                runtime.clear_selected_paths();
                let actual = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
                assert_eq!(bits(&actual), expected);

                let paths = runtime.selected_paths();
                let square = paths
                    .iter()
                    .find(|path| path.name.starts_with("square_cpu_"))
                    .unwrap();
                assert_eq!(square.workers(), if forced { 2 } else { 1 }, "{paths:?}");
                assert_eq!(
                    paths
                        .iter()
                        .filter(|path| path.name == "physical_producer")
                        .count(),
                    1
                );
                assert!(!paths.iter().any(|path| path.name == "physical_pack"));
            }
        });
    }
}

#[test]
fn physical_square_rows_keep_seeded_source_gradients() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = runtime(true);
    runtime.enter(|| {
        let (left, right) = inputs();
        let fusion = pair(&runtime, (&left, &right), true);
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        assert_eq!(
            artifact.plan().physical.as_ref().unwrap().nodes[0]
                .configuration
                .workers(),
            2
        );

        let seed = Tensor::from_iter(
            (0..131 * 129).map(|index| (index % 3) as f32 * 0.5 - 0.5),
            &[131, 129],
        )
        .unwrap();

        let mut reference = None;
        for physical in [false, true] {
            let (left, right) = inputs();
            let left = left.requires_grad(true).unwrap();
            let right = right.requires_grad(true).unwrap();

            runtime.clear_selected_paths();
            let output = if physical {
                artifact.run(&runtime, &[&left, &right])
            } else {
                fusion.apply_unfused(&runtime, &[&left, &right])
            }
            .unwrap()
            .remove(0);
            let forward = bits(&output);

            assert!(
                !runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "physical_producer")
            );

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: false,
                })
                .unwrap();

            let result = (
                forward,
                bits(&left.grad().unwrap()),
                bits(&right.grad().unwrap()),
            );

            if let Some(reference) = &reference {
                assert_eq!(&result, reference);
            } else {
                reference = Some(result);
            }
        }
    });
}

#[test]
fn physical_square_rows_bind_a_nested_single_worker_grant() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = runtime(true);
    runtime.enter(|| {
        let (left, right) = inputs();
        left.eval().unwrap();
        right.eval().unwrap();

        let fusion = pair(&runtime, (&left, &right), true);
        let expected = bits(
            &fusion
                .apply_unfused(&runtime, &[&left, &right])
                .unwrap()
                .remove(0),
        );

        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        runtime.clear_selected_paths();
        runtime
            .cpu_executor()
            .scoped_with(
                crate::runtime::AdmissionRequest::new(
                    runtime.cpu_client(),
                    1,
                    crate::runtime::AdmissionPriority::Production,
                ),
                |_| {
                    let actual = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
                    assert_eq!(bits(&actual), expected);
                },
            )
            .unwrap();

        let paths = runtime.selected_paths();
        let square = paths
            .iter()
            .find(|path| path.name == "square_cpu_scalar")
            .unwrap();
        assert_eq!(square.workers(), 1, "{paths:?}");
        assert_eq!(
            square.fallback(),
            crate::kernel::FallbackReason::SmallerGrant
        );
        assert!(paths.iter().any(|path| path.name == "physical_producer"));
    });
}

#[test]
fn physical_square_rows_require_a_shared_rhs() {
    let runtime = runtime(true);
    runtime.enter(|| {
        let (left, right) = inputs();

        let mut builder = crate::plan::Fusion::builder(&runtime);
        let left_slot = builder.input(spec(&left)).unwrap();
        let right_slot = builder.input(spec(&right)).unwrap();
        let squared = builder
            .operation(crate::ops::Square, &[right_slot])
            .unwrap()[0];
        let output = builder
            .operation(crate::ops::Matmul::new(false, false), &[left_slot, squared])
            .unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();

        assert!(
            super::super::compile_physical(&runtime, binding.region(&fusion))
                .unwrap()
                .is_none()
        );

        let expected = fusion
            .apply_unfused(&runtime, &[&left, &right])
            .unwrap()
            .remove(0);

        runtime.clear_selected_paths();
        let actual = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);
        assert_eq!(bits(&actual), bits(&expected));

        assert!(
            !runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "physical_producer")
        );
    });
}

#[test]
fn physical_square_experiment_keeps_structured_dispatch_automatic() {
    for forced in [false, true] {
        let runtime = runtime(forced);
        runtime.enter(|| {
            let input = Tensor::ones(&[17]).unwrap();
            let mut builder = crate::plan::Fusion::builder(&runtime);
            let slot = builder.input(spec(&input)).unwrap();
            let product = builder.operation(crate::ops::Mul, &[slot, slot]).unwrap()[0];
            let sum = builder.operation(crate::ops::Sum, &[product]).unwrap()[0];
            let fusion = builder.finish(&[sum]).unwrap();
            let binding = crate::plan::region::bind_nodes(&fusion, vec![spec(&input)]).unwrap();

            assert_eq!(
                crate::plan::reduction::compile_structured(&runtime, binding.region(&fusion))
                    .unwrap()
                    .is_some(),
                !forced
            );
        });
    }
}
