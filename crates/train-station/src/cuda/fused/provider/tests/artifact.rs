//! Import rejection before driver loading, and device tuning over approved artifact modules
//! that were never emitted by the runtime generator.
use std::sync::atomic::Ordering;

use crate::ErrorKind;
use crate::kernel::SelectionKind;
use crate::plan::DeclineReason;

use crate::cuda::fused::artifact::Artifact;
use crate::cuda::fused::artifact::tests::{HEADLINE as NODES, with_module_text};
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::provider::tests::support::*;
use crate::cuda::fused::provider::tests::tuning::{
    LARGE, apply_fresh, build, compile, expect, handicap, inputs, ordinal_of, policy,
};
use crate::cuda::fused::ptx::Count;

fn forbidden() -> FusedOptions {
    FusedOptions::new().with_runtime_emission(false)
}

fn artifact() -> Artifact {
    Artifact::build(&NODES, FusedOptions::new(), Count::Runtime).unwrap()
}

/// The artifact as a file pair read back: the route a deployment takes.
fn reloaded(artifact: &Artifact) -> Artifact {
    Artifact::parse(&artifact.manifest(), &artifact.ptx_bytes()).unwrap()
}

fn rig_with(options: FusedOptions, artifact: Artifact) -> Rig {
    build(options, (policy(), 64), |fused| {
        *fused = fused.clone().with_artifact(artifact);
    })
}

#[test]
fn a_checksum_valid_changed_body_is_rejected_before_driver_loading() {
    let rig = build(forbidden(), (policy(), 64), |_| {});

    for replacement in ["add.rn.bogus", "mul.rn.f32"] {
        let changed = with_module_text(artifact(), 0, ("add.rn.f32", replacement));
        let error = Artifact::parse(&changed.manifest(), &changed.ptx_bytes()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert!(error.message().contains("body differs"), "{error}");
    }

    let probe = &rig.probe;
    assert_eq!(probe.modules_loaded.load(Ordering::SeqCst), 0);
    assert_eq!((probe.requests(), probe.launches()), (0, 0));

    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report.declined().iter().any(|record| matches!(
                record.reason(),
                DeclineReason::Generator { reason, .. }
                    if reason.contains("runtime emission is disabled")
            )),
            "{:?}",
            report.declined()
        );

        assert_eq!(
            (probe.failed(), probe.generated(), probe.modules_live()),
            (0, 0, 0)
        );
        assert_eq!(
            (
                probe.emitted(),
                probe.artifact_modules(),
                probe.artifact_mismatches()
            ),
            (0, 0, 0)
        );
        assert!(probe.first_error().is_none());

        let (cols, [x, y, z]) = inputs(&rig, 777, 1);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_same(&bits(&out[0], &rig.runtime), &expect(&cols), "unfused");
        assert_eq!(probe.launches(), 0);
    });

    assert_eq!(probe.modules_loaded.load(Ordering::SeqCst), 0);
    assert_eq!(rig.probe.modules_live(), 0);
}

#[test]
fn a_changed_candidate_rejects_the_whole_import_before_driver_loading() {
    let rig = rig_with(forbidden(), reloaded(&artifact()));

    // The later candidate is checked before any module, including the default, can load.
    assert_eq!(artifact().modules()[2].block(), 128);

    for replacement in ["mul.rn.bogus", "add.rn.f32"] {
        let partial = with_module_text(artifact(), 2, ("mul.rn.f32", replacement));
        let error = Artifact::parse(&partial.manifest(), &partial.ptx_bytes()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert!(error.message().contains("body differs"), "{error}");
    }

    assert_eq!(rig.probe.modules_loaded.load(Ordering::SeqCst), 0);
    assert_eq!((rig.probe.requests(), rig.probe.launches()), (0, 0));

    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        assert_eq!(compiled.report().unwrap().variants().len(), 1);
        assert_eq!(rig.probe.modules_live(), 3);
        assert_eq!(rig.probe.schedules_pruned(), 0);
        assert_eq!(rig.probe.emitted(), 0);

        apply_fresh(&rig, &compiled, (4097, 3));
    });
}

#[test]
fn tuning_trials_over_artifact_modules_select_a_measured_neighbour_without_any_emission() {
    let rig = rig_with(forbidden().with_timing(true), artifact());
    handicap(&rig);

    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            (stats.sessions(), stats.records(), stats.measured()),
            (1, 1, 1)
        );
        assert!(
            stats.validated() >= 8,
            "every candidate was compared bitwise"
        );

        let (_, [x, y, z]) = inputs(&rig, LARGE, 1);
        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().selection(),
            SelectionKind::Measured
        );

        let used = apply_fresh(&rig, &compiled, (LARGE, 1));
        assert_ne!(
            ordinal_of(used),
            0,
            "the handicapped default lost to a neighbour"
        );

        assert_eq!(rig.probe.emitted(), 0);
        assert_eq!(rig.probe.artifact_modules(), 3);
    });
}
