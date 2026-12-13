//! Startup policies reuse resident operands without loading more modules on application.
use std::sync::Arc;
use std::time::Duration;

use train_station::cuda::fused_ptx::Count;
use train_station::cuda::{Artifact, CudaFusedProvider, CudaProvider, FusedOptions, FusedProbe};
use train_station::kernel::DispatchMode;
use train_station::plan::{Choice, CompileOptions, Executable, SpecializationPolicy};
use train_station::runtime::{CpuExecutionOptions, CpuThreading, TuningMode, TuningPolicy};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use crate::fused_support::{HEADLINE, LABEL, Rig, assert_same, bits, chain, columns, on, single};
use crate::{artifact, compile, want};

fn startup_rig(provider: &CudaProvider, options: FusedOptions, artifact: Option<Artifact>) -> Rig {
    let policy = TuningPolicy::default()
        .with_mode(TuningMode::Explicit)
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
        .with_candidates(9)
        .with_scratch_bytes(64 << 20)
        .with_trial_ceiling(Duration::from_millis(200))
        .with_session_budget(Duration::from_secs(1))
        .with_owner_budget(Duration::from_secs(10))
        .with_prepare_budget(Duration::from_secs(10));
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(DispatchMode::automatic())
        .tuning(policy)
        .install(BuiltinCpuProvider)
        .unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let probe = FusedProbe::new();
    let mut fused = CudaFusedProvider::try_new(provider)
        .unwrap()
        .options(options)
        .unwrap()
        .with_probe(Arc::clone(&probe));

    if let Some(artifact) = artifact {
        fused = fused.with_artifact(artifact);
    }

    Rig {
        runtime: builder.install(fused).unwrap().build().unwrap(),
        device,
        probe,
        provider: provider.clone(),
    }
}

fn repeat_resident(
    rig: &Rig,
    compiled: &Arc<Executable>,
    (inputs, expected): (&[&Tensor], &[u32]),
) {
    for repetitions in [1, 10, 1000] {
        let generated = matches!(
            compiled.explain(inputs).unwrap().choice(),
            Choice::Variant(_)
        );
        let before = rig.probe.launches();
        let mut output = compiled.apply(inputs).unwrap();
        output[0].eval().unwrap();

        for _ in 1..repetitions {
            drop(output);
            output = compiled.apply(inputs).unwrap();
            output[0].eval().unwrap();
        }

        assert_same(&bits(&output[0], &rig.runtime), expected, "resident result");
        assert_eq!(
            rig.probe.launches() - before,
            if generated { repetitions } else { 0 },
            "the inspected path must serve every completed call"
        );
    }
}

#[test]
fn repeated_resident_chain_bounds_modules_for_each_startup_policy() {
    let provider = CudaProvider::try_new(0, LABEL).unwrap();
    let columns = columns(3, 4097, 7);
    let expected = want(HEADLINE, &[&columns[0], &columns[1], &columns[2]]);
    let built = artifact(HEADLINE, FusedOptions::new(), Count::Runtime);
    let imported = Artifact::parse(&built.manifest(), &built.ptx_bytes()).unwrap();

    for (options, artifact, modules) in [
        (single(), None, 1),
        (FusedOptions::new(), None, 3),
        (
            FusedOptions::new().with_runtime_emission(false),
            Some(imported),
            3,
        ),
    ] {
        let from_artifact = artifact.is_some();
        let rig = startup_rig(&provider, options, artifact);
        rig.runtime.enter(|| {
            let compiled = compile(&rig, HEADLINE);
            assert_eq!(compiled.report().unwrap().variants().len(), 1);
            let ordinary = rig
                .runtime
                .compile(
                    &chain(&rig.runtime, rig.device.identity(), (1, HEADLINE)),
                    CompileOptions::new().policy(SpecializationPolicy::Disabled),
                )
                .unwrap();

            // Catalogs require distinct allocations; within a policy both paths reuse
            // these exact handles, initialized once in the shared native context.
            let inputs: Vec<Tensor> = columns
                .iter()
                .map(|column| on(&rig.device, column))
                .collect();

            for input in &inputs {
                input.eval().unwrap();
            }

            let operands = [&inputs[0], &inputs[1], &inputs[2]];
            assert_eq!(
                compiled.explain(&operands).unwrap().choice(),
                Choice::Variant(0)
            );

            if options.candidates() {
                rig.runtime.prepare(&compiled, &operands).unwrap();
                assert_eq!(rig.runtime.tuning_stats().sessions(), 1);
                assert!(rig.runtime.tuning_stats().trial_runs() > 0);
                assert_eq!(rig.runtime.tuning_stats().quarantined(), 0);
                assert_eq!(rig.runtime.tuning_stats().trial_failures(), 0);
                assert!(
                    (1..8).any(|ordinal| rig.probe.schedule_launches(ordinal) > 0),
                    "preparation must exercise a neighbouring generated schedule"
                );
            }

            let loaded = rig.probe.modules_loaded();
            let live = rig.probe.modules_live();
            assert!(
                (1..=modules).contains(&loaded),
                "rejected candidate blocks may be pruned"
            );
            assert!((1..=loaded).contains(&live));
            assert_eq!(rig.probe.emitted(), if from_artifact { 0 } else { modules });
            assert_eq!(
                rig.probe.artifact_modules(),
                if from_artifact { modules } else { 0 }
            );

            let trials = rig.runtime.tuning_stats().trial_runs();
            repeat_resident(&rig, &compiled, (&operands, &expected));
            repeat_resident(&rig, &ordinary, (&operands, &expected));

            assert_eq!(rig.runtime.tuning_stats().trial_runs(), trials);
            assert_eq!(rig.probe.modules_loaded(), loaded);
            assert_eq!(rig.probe.modules_live(), live);
            assert_eq!(rig.probe.requests(), 1);
            assert_eq!(
                (rig.probe.failed(), rig.probe.artifact_mismatches()),
                (0, 0)
            );
            assert_eq!(rig.probe.graph_instances_live(), 0);
        });

        let probe = Arc::clone(&rig.probe);
        drop(rig);

        assert_eq!(
            probe.modules_live(),
            0,
            "teardown releases the generated modules"
        );
    }

    assert_eq!(provider.unconfirmed_release_count(), 0);
}
