//! The verdicts of device tuning on the real driver: fenced trials with a measured winner,
//! noise, quarantine of a wrong schedule, export and import with target invalidation, guard
//! misses, eviction during a trial and post-launch failure. Shares the rig of
//! [`super::tuning_tests`].
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::kernel::SelectionKind;
use crate::plan::{CompileOptions, MissReason};
use crate::runtime::{ImportOutcome, QuarantineReason, TuningDecline};

use crate::cuda::context::PENDING;
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::provider::tests::support::*;
use crate::cuda::fused::provider::tests::tuning::{
    LARGE, apply_fresh, bound, build, compile, expect, handicap, inputs, launches_by_schedule,
    ordinal_of, policy, rig,
};

#[test]
#[allow(clippy::print_stderr)] // Prints the measured winner and times.
fn prepare_runs_fenced_trials_on_the_gpu_and_production_uses_the_measured_schedule() {
    let policy = policy();
    let rig = build(FusedOptions::new().with_timing(true), (policy, 64), |_| {});
    handicap(&rig);
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert_eq!((stats.sessions(), stats.records()), (1, 1));
        assert_eq!(
            (stats.measured(), stats.inconclusive()),
            (1, 0),
            "{stats:?}"
        );
        assert_eq!(stats.quarantined(), 0);

        // Bounded: the reference, then at most the pairs of the eight lanes.
        assert!(stats.trial_runs() >= 9 && stats.trial_runs() <= bound(&policy, 8));
        assert!(
            stats.validated() >= 8,
            "every candidate was compared bitwise"
        );

        // The trials launched generated kernels: every schedule was tried and counted.
        let tried = launches_by_schedule(&rig);
        assert!(tried.iter().all(|launches| *launches >= 1), "{tried:?}");
        assert_eq!(tried.iter().sum::<usize>(), rig.probe.launches());

        // Fenced end to end: the trial span contains the event-measured device time of
        // every generated launch it timed, so it cannot have ended before the fence.
        assert_eq!(rig.probe.timed(), rig.probe.launches());
        assert_eq!(rig.probe.timing_errors(), 0);
        assert!(stats.trial_nanos() >= rig.probe.gpu_nanos(), "{stats:?}");

        let handicapped = tried[0];
        let trial_launches = rig.probe.launches();

        // Production: fresh values, no retiming, a legal non-default schedule.
        let mut used = Vec::new();
        for round in 1..=4 {
            let (_, [x, y, z]) = inputs(&rig, LARGE, round);
            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            assert_eq!(explained.selection(), SelectionKind::Measured);
            used.push(apply_fresh(&rig, &compiled, (LARGE, round)));
        }

        let ordinal = ordinal_of(used[0]);
        assert!(used.iter().all(|name| *name == used[0]));
        assert_ne!(ordinal, 0, "the handicapped default lost to a neighbour");
        assert_eq!(rig.probe.schedule_launches(ordinal), tried[ordinal] + 4);
        assert_eq!(
            rig.probe.schedule_launches(0),
            handicapped,
            "the default was not run"
        );
        assert_eq!(
            rig.probe.launches(),
            trial_launches + 4,
            "one launch per call"
        );

        let after = rig.runtime.tuning_stats();
        assert_eq!(
            after.trial_runs(),
            stats.trial_runs(),
            "a hit never retimes"
        );
        assert!(after.hits() >= 4, "one hit per production call");

        eprintln!(
            "tuning evidence: winner {} trials {} fenced trial ns {} event ns {} payback {:?}",
            used[0],
            stats.trial_runs(),
            stats.trial_nanos(),
            rig.probe.gpu_nanos(),
            after.payback()
        );
    });
}

#[test]
fn noise_keeps_the_incumbent_when_no_saving_can_exceed_the_margin() {
    let rig = rig(policy().with_noise_margin_permille(10_000));
    handicap(&rig);
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert_eq!((stats.measured(), stats.inconclusive()), (0, 1));
        assert!(stats.trial_runs() >= 9, "real trials ran");

        let before = launches_by_schedule(&rig);
        assert_eq!(apply_fresh(&rig, &compiled, (LARGE, 5)), "cuda-b256-v4");
        let (_, [x, y, z]) = inputs(&rig, LARGE, 6);
        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().selection(),
            SelectionKind::Inconclusive
        );

        let after = launches_by_schedule(&rig);
        assert_eq!(after[0], before[0] + 1);
        assert_eq!(after[1..], before[1..], "only the incumbent ran");
    });
}

#[test]
fn a_wrong_schedule_is_quarantined_by_bitwise_validation_and_never_selected() {
    let rig = rig(policy());
    handicap(&rig);

    // The (256, 8) schedule reads operand 1 twice: a wrong result no launch error announces.
    let wrong = ordinal_of("cuda-b256-v8");
    rig.probe
        .inject
        .corrupt_schedule
        .store(wrong as u32 + 1, Ordering::SeqCst);

    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert!(stats.quarantined() >= 1, "{stats:?}");
        assert!(rig.probe.schedule_launches(wrong) >= 1, "it was tried");
        let diagnostics = rig.runtime.tuning_diagnostics();
        assert_eq!(diagnostics[0].reason(), QuarantineReason::WrongBits);
        assert_eq!(diagnostics[0].configuration().name(), "cuda-b256-v8");

        let tried = rig.probe.schedule_launches(wrong);
        for round in 1..=4 {
            let used = apply_fresh(&rig, &compiled, (LARGE, round));
            assert_ne!(
                used, "cuda-b256-v8",
                "a quarantined schedule is never selected"
            );
        }

        assert_eq!(
            rig.probe.schedule_launches(wrong),
            tried,
            "production never ran it"
        );
    });
}

#[test]
fn export_import_reuses_a_record_without_retiming_and_a_changed_target_invalidates_it() {
    let source = rig(policy());
    handicap(&source);
    let (blob, winner) = source.runtime.enter(|| {
        let compiled = compile(&source, 1);
        let (_, [x, y, z]) = inputs(&source, LARGE, 0);
        source.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        assert_eq!(source.runtime.tuning_stats().measured(), 1);
        let winner = apply_fresh(&source, &compiled, (LARGE, 1));
        (source.runtime.export_tuning(), winner)
    });

    assert_ne!(winner, "cuda-b256-v4");

    // A fresh runtime on the same target runs the winner without timing anything.
    let same = rig(policy());
    same.runtime.enter(|| {
        let report = same.runtime.import_tuning(&blob);
        assert_eq!(
            (report.outcome(), report.accepted()),
            (ImportOutcome::Accepted, 1)
        );

        let compiled = compile(&same, 1);
        let used = apply_fresh(&same, &compiled, (LARGE, 9));
        assert_eq!(
            used, winner,
            "the imported record names the exporter's schedule"
        );

        let stats = same.runtime.tuning_stats();
        assert_eq!(
            (stats.trial_runs(), stats.sessions(), stats.imported()),
            (0, 0, 1)
        );
        assert!(stats.hits() >= 1);
        assert_eq!(same.probe.launches(), 1, "one production launch, no trial");
        assert_eq!(same.probe.schedule_launches(ordinal_of(winner)), 1);
    });

    // Another driver word is another key: the record is never found and the call is analytical.
    let other = build(FusedOptions::new(), (policy(), 64), |fused| {
        fused.target[1] ^= 1 << 40;
    });

    other.runtime.enter(|| {
        assert_eq!(
            other.runtime.import_tuning(&blob).outcome(),
            ImportOutcome::Accepted
        );

        let compiled = compile(&other, 1);
        assert_eq!(apply_fresh(&other, &compiled, (LARGE, 9)), "cuda-b256-v4");

        let stats = other.runtime.tuning_stats();
        assert_eq!(
            (stats.hits(), stats.trial_runs()),
            (0, 0),
            "no record shared"
        );
        assert_eq!(other.probe.schedule_launches(0), 1);
    });
}

#[test]
fn a_guard_miss_shape_runs_the_unfused_expression_and_shares_no_record() {
    let rig = rig(policy());
    handicap(&rig);
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 8192);
        let (cols, [x, y, z]) = inputs(&rig, 100, 0);
        let explained = compiled.explain(&[&x, &y, &z]).unwrap();
        assert_eq!(explained.miss(), Some(MissReason::BelowMinimum));

        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert_eq!((stats.records(), stats.trial_runs()), (0, 0));
        assert_eq!(stats.declined(TuningDecline::NoCandidates), 1);
        assert_eq!(rig.probe.launches(), 0, "no generated launch for a miss");

        let (_, [x2, y2, z2]) = inputs(&rig, 1 << 16, 1);
        rig.runtime.prepare(&compiled, &[&x2, &y2, &z2]).unwrap();
        assert_eq!(rig.runtime.tuning_stats().records(), 1);

        let launches = rig.probe.launches();
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(
            rig.probe.launches(),
            launches,
            "the miss never reaches the entry"
        );

        assert_same(&bits(&out[0], &rig.runtime), &expect(&cols), "unfused");
        assert_eq!(
            rig.runtime.tuning_stats().hits(),
            0,
            "the miss consulted no record"
        );
    });
}

#[test]
fn eviction_during_a_trial_keeps_every_module_and_the_context_until_the_last_owner() {
    let rig = build(FusedOptions::new(), (policy(), 1), |_| {});
    handicap(&rig);
    let context = Arc::clone(&rig.provider.context);
    let weak = Arc::downgrade(&context);
    let (probe, runtime) = (Arc::clone(&rig.probe), rig.runtime.clone());
    let window = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opened = Arc::clone(&window);

    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        assert_eq!(probe.modules_live(), 3);
        let (_, [x, y, z]) = inputs(&rig, 1 << 16, 0);

        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let before = runtime.plan_cache_stats().evictions;
                // A host definition evicts the artifact from the one-entry cache.
                let other = chain(&runtime, crate::runtime::CPU_DEVICE, (1, MUL_ADD));
                drop(runtime.compile(&other, CompileOptions::new()).unwrap());
                assert!(runtime.plan_cache_stats().evictions > before, "evicted");
                assert_eq!(probe.modules_live(), 3, "every schedule's module stays");
                opened.store(true, Ordering::SeqCst);
            }))
        });
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        assert!(
            window.load(Ordering::SeqCst),
            "the window ran inside a trial"
        );
        assert_eq!(
            rig.runtime.tuning_stats().sessions(),
            1,
            "the trial completed"
        );
        assert_eq!(rig.probe.modules_live(), 3);

        drop(compiled);
        assert_eq!(
            rig.probe.modules_live(),
            0,
            "the last owner unloaded them all"
        );
    });

    assert_eq!(
        rig.probe.modules_loaded.load(Ordering::SeqCst),
        rig.probe.modules_unloaded.load(Ordering::SeqCst),
        "each module unloaded exactly once"
    );

    drop((rig.runtime, rig.provider, context));
    assert!(weak.upgrade().is_none(), "the context was released");
}

#[test]
fn a_post_launch_failure_in_a_trial_is_terminal_never_replayed_and_leaks_nothing() {
    let rig = rig(policy());
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, 1 << 16, 0);

        rig.probe
            .inject
            .fail_after_enqueue
            .store(true, Ordering::SeqCst);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            rig.probe.launches(),
            1,
            "the incumbent trial launched once, no replay"
        );
        assert_eq!((stats.trial_failures(), stats.measured()), (1, 0));
        assert_eq!(stats.payback(), None);

        rig.probe
            .inject
            .fail_after_enqueue
            .store(false, Ordering::SeqCst);
        assert_eq!(apply_fresh(&rig, &compiled, (1 << 16, 3)), "cuda-b256-v4");
        assert_eq!(rig.probe.modules_live(), 3);
    });

    let probe = Arc::clone(&rig.probe);
    drop(rig);
    assert_eq!(probe.modules_live(), 0, "nothing leaked");
}
