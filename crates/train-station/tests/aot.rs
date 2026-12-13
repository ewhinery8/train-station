#![cfg(feature = "cuda")]
//! Real-device acceptance of the build-produced artifact route: an installed artifact serves
//! the request with runtime emission forbidden (the emitter never runs at compile or apply
//! time), mismatches decline or fall back to runtime emission, and generation that is
//! disabled leaves the ordinary device kernels usable.
mod fused_support;
mod startup;
use fused_support::*;
use std::sync::Arc;
use train_station::cuda::fused_ptx::{Count, FusedNode, FusedOp, Operand};
use train_station::cuda::{Artifact, CudaProvider, FusedOptions, Mismatch};
use train_station::kernel::DispatchMode;
use train_station::operation::TensorSpec;
use train_station::plan::{
    CompileOptions, DeclineReason, Executable, Producer, Specialization, SpecializationPolicy,
    VariantKind,
};
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

/// The artifact's node list of a test chain, wired exactly as the recognizer reads it.
fn nodes(steps: &[Step]) -> Vec<FusedNode> {
    steps
        .iter()
        .enumerate()
        .map(|(index, step)| {
            let op = match step.op {
                Op::Add => FusedOp::Add,
                Op::Mul => FusedOp::Mul,
            };
            let external = Operand::Input((index + 1) as u8);
            let (left, right) = match (index, step.flipped) {
                (0, _) => (Operand::Input(0), Operand::Input(1)),
                (_, false) => (Operand::Previous, external),
                (_, true) => (external, Operand::Previous),
            };
            FusedNode { op, left, right }
        })
        .collect()
}

fn artifact(steps: &[Step], options: FusedOptions, count: Count) -> Artifact {
    Artifact::build(&nodes(steps), options, count).unwrap()
}

/// No runtime emission: the artifact (or nothing) must serve.
fn forbidden() -> FusedOptions {
    FusedOptions::new().with_runtime_emission(false)
}

fn compile(rig: &Rig, steps: &[Step]) -> Arc<Executable> {
    let definition = chain(&rig.runtime, rig.device.identity(), (1, steps));
    rig.runtime.compile(&definition, served(1)).unwrap()
}

fn exact_options(rig: &Rig, count: usize) -> CompileOptions {
    let spec = TensorSpec::new(
        train_station::F32_DTYPE.identity(),
        train_station::tensor::Layout::from_shape(&[count], 4).unwrap(),
        rig.device.identity(),
    );
    served(1).specialize(Specialization::Exact(Box::from([
        spec.clone(),
        spec.clone(),
        spec,
    ])))
}

fn want(steps: &[Step], columns: &[&[u32]]) -> Vec<u32> {
    (0..columns[0].len())
        .map(|row| {
            expected(
                steps,
                &columns.iter().map(|column| column[row]).collect::<Vec<_>>(),
            )
        })
        .collect()
}

fn run(rig: &Rig, compiled: &Arc<Executable>, columns: &[&[u32]]) -> Vec<u32> {
    let inputs: Vec<Tensor> = columns
        .iter()
        .map(|column| on(&rig.device, column))
        .collect();
    let refs: Vec<&Tensor> = inputs.iter().collect();
    bits(&compiled.apply(&refs).unwrap()[0], &rig.runtime)
}

fn last_path(rig: &Rig) -> &'static str {
    rig.runtime
        .selected_paths()
        .last()
        .map_or("none", |path| path.name)
}

#[test]
fn an_artifact_serves_the_chain_with_runtime_emission_forbidden_and_the_emitter_never_runs() {
    let [x, y, z] = triples();
    let total = x.len();
    let built = artifact(HEADLINE, FusedOptions::new(), Count::Runtime);

    // Import verifies the full body once; the runtime generator never emits or rechecks it.
    let imported = Artifact::parse(&built.manifest(), &built.ptx_bytes()).unwrap();
    let rig = rig_artifact(forbidden(), imported);
    let emitting = default_rig();

    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        let report = compiled.report().unwrap();

        assert_eq!(report.variants().len(), 1, "{:?}", report.declined());
        assert_eq!(report.variants()[0].kind(), VariantKind::Shape);
        assert!(matches!(
            report.variants()[0].producer(),
            Producer::Generator(identity) if identity.name == rig.device.context()
        ));

        // Compile time: the three blocks of the default schedules came from the artifact.
        let probe = &rig.probe;
        assert_eq!(
            (
                probe.requests(),
                probe.generated(),
                probe.failed(),
                probe.declined()
            ),
            (1, 1, 0, 0)
        );
        assert_eq!(
            (
                probe.emitted(),
                probe.artifact_modules(),
                probe.modules_live()
            ),
            (0, 3, 3)
        );
        assert_eq!(probe.artifact_mismatches(), 0);

        let mut applied = 0;
        let mut compare = |columns: &[&[u32]], what: &str| {
            rig.runtime.clear_selected_paths();
            let got = run(&rig, &compiled, columns);
            applied += 1;
            assert_eq!(rig.probe.launches(), applied, "{what}");
            assert_eq!(last_path(&rig), "generated_device", "{what}");
            assert_same(&got, &want(HEADLINE, columns), what);
            got
        };

        let from_artifact = compare(&[&x, &y, &z], "special triples");

        for take in (1..=70).chain([255, 256, 257, 1000, total - 1]) {
            compare(
                &[&x[..take], &y[..take], &z[..take]],
                &format!("take {take}"),
            );
        }

        let big = columns(3, (1 << 20) + 3, 5);
        compare(&[&big[0], &big[1], &big[2]], "large with a partial thread");

        // Applying never emits.
        assert_eq!(rig.probe.emitted(), 0);
        assert_eq!(rig.probe.artifact_modules(), 3);

        // The same bits as runtime emission of the same spec set, which does count emission.
        emitting.runtime.enter(|| {
            let compiled = compile(&emitting, HEADLINE);
            assert_eq!(emitting.probe.emitted(), 3, "the positive control counts");
            assert_eq!(emitting.probe.artifact_modules(), 0);
            assert_same(
                &run(&emitting, &compiled, &[&x, &y, &z]),
                &from_artifact,
                "runtime emission",
            );
        });
    });

    drop(rig.runtime);
    assert_eq!(rig.probe.modules_live(), 0);
}

#[test]
fn an_artifact_for_another_chain_declines_when_emission_is_forbidden_and_the_unfused_expression_serves()
 {
    let rig = rig_artifact(
        forbidden(),
        artifact(MUL_ADD, FusedOptions::new(), Count::Runtime),
    );
    let cols = columns(3, 777, 2);
    let refs: [&[u32]; 3] = [&cols[0], &cols[1], &cols[2]];

    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report.declined().iter().any(|record| matches!(
                record.reason(),
                DeclineReason::Generator { reason, .. } if reason == Mismatch::Chain.reason()
            )),
            "{:?}",
            report.declined()
        );

        let probe = &rig.probe;
        assert_eq!(
            (
                probe.declined(),
                probe.artifact_mismatches(),
                probe.failed(),
                probe.generated()
            ),
            (1, 1, 0, 0)
        );
        assert_eq!((probe.emitted(), probe.modules_live()), (0, 0));

        rig.runtime.clear_selected_paths();
        let got = run(&rig, &compiled, &refs);
        assert_same(&got, &want(HEADLINE, &refs), "unfused expression");
        assert_eq!(rig.probe.launches(), 0);
        assert_ne!(last_path(&rig), "generated_device");

        // The served chain is the one the artifact carries.
        let other = chain(&rig.runtime, rig.device.identity(), (1, MUL_ADD));
        let compiled = rig.runtime.compile(&other, served(1)).unwrap();
        assert_eq!(compiled.report().unwrap().variants().len(), 1);
        assert_same(
            &run(&rig, &compiled, &refs),
            &want(MUL_ADD, &refs),
            "the artifact's own chain",
        );
        assert_eq!((rig.probe.emitted(), rig.probe.launches()), (0, 1));
    });
}

#[test]
fn a_mismatched_artifact_falls_back_to_runtime_emission_when_it_is_allowed() {
    let rig = rig_artifact(
        FusedOptions::new(),
        artifact(MUL_ADD, FusedOptions::new(), Count::Runtime),
    );
    let cols = columns(3, 777, 9);
    let refs: [&[u32]; 3] = [&cols[0], &cols[1], &cols[2]];

    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        assert_eq!(compiled.report().unwrap().variants().len(), 1);

        let probe = &rig.probe;
        assert_eq!(
            (
                probe.artifact_mismatches(),
                probe.artifact_modules(),
                probe.emitted()
            ),
            (1, 0, 3)
        );
        assert_eq!(
            (probe.generated(), probe.declined(), probe.failed()),
            (1, 0, 0)
        );

        rig.runtime.clear_selected_paths();
        assert_same(
            &run(&rig, &compiled, &refs),
            &want(HEADLINE, &refs),
            "runtime emission",
        );
        assert_eq!(last_path(&rig), "generated_device");
        assert_eq!(rig.probe.launches(), 1);
    });
}

#[test]
fn count_mode_and_schedule_sets_that_the_artifact_does_not_carry_are_specific_mismatches() {
    let cols = columns(3, 37, 4);
    let refs: [&[u32]; 3] = [&cols[0], &cols[1], &cols[2]];

    // A runtime-count artifact serves the shape variant; the exact request is declined.
    let rig = rig_artifact(
        forbidden(),
        artifact(HEADLINE, FusedOptions::new(), Count::Runtime),
    );
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let compiled = rig
            .runtime
            .compile(&definition, exact_options(&rig, 37))
            .unwrap();

        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 1, "{:?}", report.declined());
        assert_eq!(report.variants()[0].kind(), VariantKind::Shape);
        assert!(report.declined().iter().any(|record| matches!(
            record.reason(),
            DeclineReason::Generator { reason, .. } if reason == Mismatch::Count.reason()
        )));
        assert_eq!((rig.probe.emitted(), rig.probe.artifact_modules()), (0, 3));
    });

    // An exact-count artifact serves its extent through the exact variant; the shape request
    // is declined.
    let options = single().with_runtime_emission(false);
    let rig = rig_artifact(options, artifact(HEADLINE, single(), Count::Exact(37)));
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let compiled = rig
            .runtime
            .compile(&definition, exact_options(&rig, 37))
            .unwrap();
        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 1, "{:?}", report.declined());
        assert_eq!(report.variants()[0].kind(), VariantKind::Exact);
        assert_eq!((rig.probe.emitted(), rig.probe.artifact_modules()), (0, 1));
        rig.runtime.clear_selected_paths();
        assert_same(
            &run(&rig, &compiled, &refs),
            &want(HEADLINE, &refs),
            "exact",
        );
        assert_eq!(last_path(&rig), "generated_device");
    });

    // An artifact built for one candidate set does not serve a provider that publishes more.
    let rig = rig_artifact(forbidden(), artifact(HEADLINE, single(), Count::Runtime));
    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        assert!(
            compiled
                .report()
                .unwrap()
                .declined()
                .iter()
                .any(|record| matches!(
                    record.reason(),
                    DeclineReason::Generator { reason, .. } if reason == Mismatch::Modules.reason()
                ))
        );
        assert_eq!((rig.probe.emitted(), rig.probe.modules_live()), (0, 0));
    });
}

#[test]
fn disabled_generation_keeps_the_ordinary_device_kernels_usable() {
    let cols = columns(3, 513, 6);
    let refs: [&[u32]; 3] = [&cols[0], &cols[1], &cols[2]];
    let expected_bits = want(HEADLINE, &refs);

    // (a) No fused provider: ordinary Add, Mul and Matmul on the device.
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(DispatchMode::automatic())
        .install(BuiltinCpuProvider)
        .unwrap();

    let provider = CudaProvider::try_new(0, LABEL).unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let [x, y, z] = [0, 1, 2].map(|column| on(&device, refs[column]));
        let sum = x.add(&y).unwrap().mul(&z).unwrap();

        assert_same(
            &bits(&sum, &runtime),
            &expected_bits,
            "ordinary add then mul",
        );

        let left = Tensor::full(&[4, 8], 0.5)
            .unwrap()
            .to_device(&device)
            .unwrap();
        let right = Tensor::full(&[8, 3], 0.25)
            .unwrap()
            .to_device(&device)
            .unwrap();
        let product = left.matmul(&right).unwrap();
        let host = product.to_device(runtime.cpu_device().unwrap()).unwrap();

        assert!(
            host.host_read::<f32>()
                .unwrap()
                .as_ref()
                .iter()
                .all(|value| *value == 1.0)
        );
    });

    // (b) The provider installed, runtime emission forbidden and no artifact: every request
    // is declined with the stated reason, the ordinary kernels serve.
    let rig = rig(forbidden(), DispatchMode::automatic());
    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(report.declined().iter().any(|record| matches!(
            record.reason(),
            DeclineReason::Generator { reason, .. }
                if reason.contains("runtime emission is disabled")
        )));
        assert_same(&run(&rig, &compiled, &refs), &expected_bits, "declined");
        assert_eq!(
            (
                rig.probe.emitted(),
                rig.probe.launches(),
                rig.probe.modules_live()
            ),
            (0, 0, 0)
        );
    });

    // (c) The artifact installed but specialization disabled by policy: nothing generated.
    let rig = rig_artifact(
        forbidden(),
        artifact(HEADLINE, FusedOptions::new(), Count::Runtime),
    );
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let compiled = rig
            .runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        assert_same(
            &run(&rig, &compiled, &refs),
            &expected_bits,
            "policy disabled",
        );
        assert_eq!((rig.probe.requests(), rig.probe.launches()), (0, 0));
    });
}

#[test]
fn graph_launches_and_candidate_schedules_work_over_artifact_loaded_modules() {
    let options = forbidden().with_graphs(true);
    let rig = rig_artifact(
        options,
        artifact(HEADLINE, FusedOptions::new(), Count::Runtime),
    );
    rig.runtime.enter(|| {
        let compiled = compile(&rig, HEADLINE);
        assert_eq!((rig.probe.emitted(), rig.probe.artifact_modules()), (0, 3));

        for round in 0..4 {
            let cols = columns(3, 1000 + round, round);
            let refs: [&[u32]; 3] = [&cols[0], &cols[1], &cols[2]];
            assert_same(
                &run(&rig, &compiled, &refs),
                &want(HEADLINE, &refs),
                "graph launch",
            );
        }

        assert_eq!(rig.probe.launches(), 4);
        assert!(
            rig.probe.graph_launches() >= 3,
            "{}",
            rig.probe.graph_launches()
        );
        assert!(rig.probe.graph_builds() >= 1);
        assert_eq!(rig.probe.emitted(), 0);
    });
}
