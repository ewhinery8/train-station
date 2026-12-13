//! Device candidate tuning inside 77's protocol, on the fake host-backed device: fenced
//! trials, disabled and inconclusive behaviour, quarantine of a wrong schedule, export and
//! import with target invalidation, guard misses, ownership through eviction, failure and
//! the absence of production synchronization. Costs are scripted by host sleeps in the
//! fake entry and kernels, so verdicts do not depend on machine speed; they are checked only
//! where those sleeps hold (see [`verdicts_checked`]).
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use train_station::Tensor;
use train_station::kernel::SelectionKind;
use train_station::plan::{Choice, CompileLimits, CompileOptions, Executable, MissReason};
use train_station::runtime::{
    ImportOutcome, QuarantineReason, TuningDecline, TuningMode, TuningPolicy,
};

use super::generated_fixture::{Fixture, bits, chain, on, tuned_fixture, unfused, values};
use super::support::FOREIGN;

pub(super) const SCHEDULES: usize = 4;
/// Candidate cost of the slow schedules, the fast one and each fake unfused kernel.
pub(super) const SLOW: u64 = 3000;
pub(super) const FAST: u64 = 100;
pub(super) const KERNEL: u64 = 2000;

pub(super) fn served(floor: usize) -> CompileOptions {
    CompileOptions::new().limits(CompileLimits {
        min_elements: floor,
        ..CompileLimits::DEFAULT
    })
}

/// Explicit mode (only `prepare` starts trials) with budgets that fit the scripted costs and
/// work gates low enough that the 96-element calls consult the table.
pub(super) fn policy() -> TuningPolicy {
    TuningPolicy::default()
        .with_mode(TuningMode::Explicit)
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
        .with_trial_ceiling(Duration::from_secs(1))
        .with_session_budget(Duration::from_secs(2))
        .with_owner_budget(Duration::from_secs(20))
        .with_prepare_budget(Duration::from_secs(10))
        .with_measured_pairs(4)
}

/// Whether this run checks tuning verdicts: which schedule wins. A verdict compares host sleeps
/// of `FAST` and `SLOW` microseconds, which shared CI hosts do not keep apart. On CI, or where
/// a probe of those sleeps overlaps, only correctness is checked: output bits, launches,
/// fencing, validation, records and admission.
pub(super) fn verdicts_checked() -> bool {
    static CHECKED: OnceLock<bool> = OnceLock::new();
    *CHECKED.get_or_init(|| {
        if std::env::var_os("CI").is_some() {
            return false;
        }
        let longest_fast = (0..8)
            .map(|_| {
                let start = Instant::now();
                std::thread::sleep(Duration::from_micros(FAST));
                start.elapsed()
            })
            .max()
            .unwrap_or_default();
        longest_fast * 4 < Duration::from_micros(SLOW)
    })
}

/// The schedule a prepared record serves for `inputs`, when tuning measured a winner.
pub(super) fn winner(compiled: &Arc<Executable>, inputs: [&Tensor; 3]) -> Option<usize> {
    let explained = compiled.explain(&inputs).unwrap();
    (explained.selection() == SelectionKind::Measured)
        .then(|| usize::from(explained.schedule_ordinal().unwrap()))
}

/// Schedule 2 is fast; the source (two sleeping kernels) is slower than every schedule.
pub(super) fn script(rig: &Fixture) {
    for (ordinal, nap) in [SLOW, SLOW, FAST, SLOW].into_iter().enumerate() {
        rig.probe.sleep_micros[ordinal].store(nap, Ordering::SeqCst);
    }

    rig.probe.binary_micros.store(KERNEL, Ordering::SeqCst);
}

pub(super) fn rig(policy: TuningPolicy) -> Fixture {
    let rig = tuned_fixture(1, SCHEDULES, Some(policy));
    script(&rig);
    rig
}

pub(super) fn compiled(rig: &Fixture, floor: usize) -> Arc<Executable> {
    rig.runtime
        .compile(&chain(&rig.runtime, FOREIGN, false), served(floor))
        .unwrap()
}

pub(super) fn operands(rig: &Fixture, count: usize, salt: usize) -> [Tensor; 3] {
    [0, 1, 2].map(|column| on(&rig.device, &values(count, salt * 3 + column)))
}

pub(super) fn runs(rig: &Fixture) -> usize {
    rig.probe.count(|probe| &probe.runs)
}

pub(super) fn ordinal_runs(rig: &Fixture, ordinal: usize) -> usize {
    rig.probe.ordinal_runs[ordinal].load(Ordering::SeqCst)
}

/// The most trial runs a prepare can make: the reference, then per lane (`lanes`) the
/// warmup and measured pairs, and the confirmation pairs, two runs each.
pub(super) fn bound(policy: &TuningPolicy, lanes: u64) -> u64 {
    1 + 2
        * (lanes * u64::from(policy.warmup_pairs() + policy.measured_pairs())
            + u64::from(policy.confirmation_pairs()))
}

#[test]
fn disabled_tuning_keeps_the_default_schedule_and_launches_nothing_extra() {
    let rig = rig(policy().with_mode(TuningMode::Disabled));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let error = rig
            .runtime
            .prepare(&compiled, &operands(&rig, 64, 0).each_ref())
            .unwrap_err();
        assert_eq!(error.kind(), train_station::ErrorKind::Catalog);

        for round in 0..3 {
            let [x, y, z] = operands(&rig, 64, round);
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z])
            );
        }

        assert_eq!(
            (runs(&rig), ordinal_runs(&rig, 0)),
            (3, 3),
            "one launch per call"
        );
        assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), 0);

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            (stats.sessions(), stats.trial_runs(), stats.hits()),
            (0, 0, 0)
        );
        assert_eq!(stats.records(), 0);
    });
}

#[test]
fn prepare_runs_fenced_trials_and_production_then_runs_the_measured_winner_on_fresh_inputs() {
    let policy = policy();
    let rig = rig(policy);
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        let verdicts = verdicts_checked();
        assert_eq!((stats.sessions(), stats.records()), (1, 1), "{stats:?}");
        if verdicts {
            assert_eq!(stats.measured(), 1, "{stats:?}");
        }

        // Fenced: every generated trial launch waited for its completion inside the timed
        // span (the fake counts one wait per run), and none replayed.
        assert_eq!(rig.probe.count(|probe| &probe.waits), runs(&rig));
        // Reference (source) + at most the bounded pairs of 3 schedules and the source.
        assert!(stats.trial_runs() >= 5 && stats.trial_runs() <= bound(&policy, 4));
        assert!(stats.validated() >= 3, "candidates were compared bitwise");
        assert_eq!(stats.quarantined(), 0);

        for ordinal in 0..SCHEDULES {
            assert!(
                ordinal_runs(&rig, ordinal) >= 1,
                "schedule {ordinal} was tried"
            );
        }

        // The payback is recorded with its extra cost.
        if verdicts {
            assert!(
                stats
                    .payback()
                    .is_some_and(|payback| payback.saving_nanos() > 0)
            );
        }

        let after = (runs(&rig), stats.trial_runs());
        for round in 1..=5 {
            let [x, y, z] = operands(&rig, 96, round);
            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            if verdicts {
                assert_eq!(explained.selection(), SelectionKind::Measured);
                assert_eq!(explained.schedule_ordinal(), Some(2));
            }
            assert_eq!(explained.operations(), Some(2 * 96));
            assert_eq!(explained.logical_bytes(), 2 * 3 * 4 * 96);
            assert_eq!(
                explained.issued_bytes_estimate(),
                None,
                "shape provider traffic is undeclared"
            );
            assert_eq!(explained.launches(), None);
            assert!(explained.binding_pending());
            let configuration = explained.configuration().unwrap();
            if verdicts {
                assert_eq!(configuration.identity().name(), "fake-s2");
            }

            rig.runtime.clear_selected_paths();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z]),
                "fresh values, round {round}"
            );
            if verdicts {
                assert_eq!(
                    rig.probe.ordinal.load(Ordering::SeqCst),
                    2,
                    "the winner runs"
                );
            }
            assert_eq!(
                explained.schedule_ordinal(),
                Some(rig.probe.ordinal.load(Ordering::SeqCst))
            );

            let paths = rig.runtime.selected_paths();
            let executed = paths
                .iter()
                .find(|path| path.name == "generated_device")
                .unwrap();
            assert_eq!(configuration.parameters(), executed.parameters());
        }

        let stats = rig.runtime.tuning_stats();
        assert_eq!(runs(&rig), after.0 + 5, "one launch per production call");
        assert_eq!(stats.trial_runs(), after.1, "a hit never retimes");
        assert!(stats.hits() >= 5);
    });
}

#[test]
fn noise_keeps_the_incumbent_when_no_saving_can_exceed_the_margin() {
    // A margin of 100 percent can never be exceeded by a saving of the incumbent's time.
    let rig = rig(policy().with_noise_margin_permille(10_000));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert_eq!((stats.sessions(), stats.measured()), (1, 0), "{stats:?}");

        let [x, y, z] = operands(&rig, 96, 1);
        if verdicts_checked() {
            assert_eq!(stats.inconclusive(), 1, "{stats:?}");
            assert!(stats.trial_runs() >= 5, "it did measure");
            assert_eq!(
                compiled.explain(&[&x, &y, &z]).unwrap().selection(),
                SelectionKind::Inconclusive
            );
        }

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), 0, "the incumbent");
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );
    });
}

#[test]
fn a_wrong_schedule_is_quarantined_by_bitwise_validation_and_never_selected() {
    let rig = rig(policy());
    // The fast schedule writes a wrong bit: only validation can reject it.
    rig.probe.corrupt.store(3, Ordering::SeqCst);
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert!(stats.quarantined() >= 1);
        // The other schedules sleep alike; where host sleeps are coarse one may still beat
        // the default. Only the wrong schedule is ruled out, below.
        assert!(stats.measured() <= 1);

        let diagnostics = rig.runtime.tuning_diagnostics();
        assert_eq!(diagnostics[0].reason(), QuarantineReason::WrongBits);
        assert_eq!(diagnostics[0].configuration().name(), "fake-s2");
        assert!(ordinal_runs(&rig, 2) >= 1, "it was tried");

        for round in 1..=3 {
            let [x, y, z] = operands(&rig, 96, round);
            // The production path runs the default and is correct.
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_ne!(rig.probe.ordinal.load(Ordering::SeqCst), 2);
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z])
            );
        }
    });
}

#[test]
fn export_import_reuses_a_record_without_retiming_and_a_changed_target_invalidates_it() {
    let source = rig(policy());
    let (blob, winner) = source.runtime.enter(|| {
        let compiled = compiled(&source, 1);
        let [x, y, z] = operands(&source, 96, 0);
        source.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = source.runtime.tuning_stats();
        if verdicts_checked() {
            assert_eq!(stats.measured(), 1, "{stats:?}");
        }
        (
            source.runtime.export_tuning(),
            winner(&compiled, [&x, &y, &z]),
        )
    });

    // A fresh runtime on the same target takes the record and runs its winner untimed. A run
    // whose sleeps measured no winner has no winner to carry.
    if let Some(winner) = winner {
        if verdicts_checked() {
            assert_eq!(winner, 2);
        }
        let same = rig(policy());
        same.runtime.enter(|| {
            let report = same.runtime.import_tuning(&blob);
            assert_eq!(
                (report.outcome(), report.accepted()),
                (ImportOutcome::Accepted, 1)
            );

            let compiled = compiled(&same, 1);
            let [x, y, z] = operands(&same, 96, 7);
            assert_eq!(
                compiled.explain(&[&x, &y, &z]).unwrap().selection(),
                SelectionKind::Analytical,
                "an import is revalidated by the first call, not by explain"
            );

            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(
                usize::from(same.probe.ordinal.load(Ordering::SeqCst)),
                winner
            );
            assert_eq!(
                bits(&same.runtime, &out[0]),
                unfused(&same.runtime, [&x, &y, &z])
            );

            let stats = same.runtime.tuning_stats();
            assert_eq!(
                (stats.trial_runs(), stats.sessions(), stats.imported()),
                (0, 0, 1)
            );
            assert!(stats.hits() >= 1);
            assert_eq!(
                (ordinal_runs(&same, 0), ordinal_runs(&same, winner)),
                (0, 1)
            );
        });
    }

    // The same blob on another driver is another key: the record is never found.
    let other = tuned_fixture(1, SCHEDULES, Some(policy()));
    script(&other);
    other.probe.driver.store(2, Ordering::SeqCst);
    other.runtime.enter(|| {
        assert_eq!(
            other.runtime.import_tuning(&blob).outcome(),
            ImportOutcome::Accepted
        );
        let compiled = compiled(&other, 1);
        let [x, y, z] = operands(&other, 96, 7);

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(other.probe.ordinal.load(Ordering::SeqCst), 0, "analytical");
        assert_eq!(
            bits(&other.runtime, &out[0]),
            unfused(&other.runtime, [&x, &y, &z])
        );

        let stats = other.runtime.tuning_stats();
        assert_eq!(
            (stats.hits(), stats.trial_runs()),
            (0, 0),
            "no record shared"
        );
    });
}

#[test]
fn generated_schedule_admission_precedes_submission_rechecks_imported_schedule() {
    let source = rig(policy());
    let (blob, winner) = source.runtime.enter(|| {
        let compiled = compiled(&source, 1);
        let inputs = operands(&source, 96, 0);
        source
            .runtime
            .prepare(&compiled, &inputs.each_ref())
            .unwrap();
        let stats = source.runtime.tuning_stats();
        if verdicts_checked() {
            assert_eq!(stats.measured(), 1, "{stats:?}");
        }
        (
            source.runtime.export_tuning(),
            winner(&compiled, inputs.each_ref()),
        )
    });
    // Admission is rechecked on an imported winner; a run that measured none has none.
    let Some(winner) = winner else {
        return;
    };

    for rejection in [None, Some(false), Some(true)] {
        let winner_legal = rejection.is_none();
        let target = rig(policy());

        // This entry lists the same schedules and target identity; applicability is
        // still the receiving entry's actual extent predicate, never the imported record.
        match rejection {
            None => {}
            Some(false) => target.probe.minimums[winner].store(128, Ordering::SeqCst),
            Some(true) => target.probe.resources[winner]
                .set(
                    train_station::kernel::ResourceRequirements::new(1)
                        .with_scratch(1024 * 1024, false),
                )
                .unwrap(),
        }

        target.runtime.enter(|| {
            let report = target.runtime.import_tuning(&blob);
            assert_eq!(
                (report.outcome(), report.accepted()),
                (ImportOutcome::Accepted, 1)
            );

            let compiled = compiled(&target, 1);
            let inputs = operands(&target, 96, 7);
            let explained = compiled.explain(&inputs.each_ref()).unwrap();
            assert_eq!(explained.choice(), Choice::Variant(0));

            let output = compiled.apply(&inputs.each_ref()).unwrap();
            let ordinal = if winner_legal { winner } else { 0 };
            assert_eq!(
                usize::from(target.probe.ordinal.load(Ordering::SeqCst)),
                ordinal
            );
            assert_eq!(runs(&target), 1);
            assert_eq!(target.runtime.tuning_stats().trial_runs(), 0);

            assert_eq!(
                bits(&target.runtime, &output[0]),
                unfused(&target.runtime, inputs.each_ref())
            );

            if !winner_legal {
                assert_eq!(ordinal_runs(&target, winner), 0);
                assert!(target.runtime.tuning_stats().import_ineligible() > 0);
            }
        });
    }
}

#[test]
fn a_guard_miss_shape_uses_the_unfused_path_and_shares_no_record() {
    let rig = rig(policy());
    rig.runtime.enter(|| {
        // Shape class from 64 elements; 16 misses its guard.
        let compiled = compiled(&rig, 64);
        let [x, y, z] = operands(&rig, 16, 0);
        let explained = compiled.explain(&[&x, &y, &z]).unwrap();
        assert_eq!(explained.choice(), Choice::Fallback);
        assert_eq!(explained.miss(), Some(MissReason::BelowMinimum));

        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert_eq!((stats.records(), stats.trial_runs()), (0, 0));
        assert_eq!(stats.declined(TuningDecline::NoCandidates), 1);
        assert_eq!(runs(&rig), 0, "no generated launch for a miss");

        // An admitted shape gets its own record; the missing shape still shares none.
        let [x2, y2, z2] = operands(&rig, 128, 1);
        rig.runtime.prepare(&compiled, &[&x2, &y2, &z2]).unwrap();
        assert_eq!(rig.runtime.tuning_stats().records(), 1);

        let launches = runs(&rig);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(runs(&rig), launches, "the miss does not reach the entry");

        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );

        let hits = rig.runtime.tuning_stats().hits();
        let out = compiled.apply(&[&x2, &y2, &z2]).unwrap();
        if verdicts_checked() {
            assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), 2);
        }
        assert_eq!(rig.runtime.tuning_stats().hits(), hits + 1);
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x2, &y2, &z2])
        );
    });
}
