//! Ownership, failure and gating of device tuning: eviction during a trial, terminal post-launch
//! failure, no synchronization on measured records, automatic stepping, the work gate and
//! non-replayable entries.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::plan::Producer;
use train_station::runtime::{TuningDecline, TuningMode, TuningPolicy};

use super::generated_fixture::{IDENTITY, PENDING, bits, tuned_fixture, unfused};
use super::support::FOREIGN;
use super::tuning::*;

#[test]
fn compiled_reference_budget_precedes_launch() {
    const ELEMENTS: usize = 65_537;
    const OUTPUT_BYTES: u64 = (ELEMENTS * 4) as u64;
    for mode in [TuningMode::Explicit, TuningMode::Automatic] {
        for allowance in [1, 2 * OUTPUT_BYTES, 8 * 1024 * 1024] {
            let rig = rig(policy()
                .with_mode(mode)
                .with_minimum_reuse(1)
                .with_scratch_bytes(allowance));
            rig.runtime.enter(|| {
                let compiled = compiled(&rig, 1);
                let [x, y, z] = operands(&rig, ELEMENTS, 0);
                let before = rig.runtime.memory_diagnostics().peak_charged;
                let downloads = rig.state.downloads.load(Ordering::SeqCst);
                let mut production = None;
                let mut produced = 0;

                if mode == TuningMode::Explicit {
                    rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
                } else {
                    for _ in 0..400 {
                        production = Some(compiled.apply(&[&x, &y, &z]).unwrap());
                        produced += 1;
                        let stats = rig.runtime.tuning_stats();
                        if stats.measured()
                            + stats.inconclusive()
                            + stats.declined(TuningDecline::Memory)
                            > 0
                        {
                            break;
                        }
                    }
                }

                let stats = rig.runtime.tuning_stats();

                if allowance <= 2 * OUTPUT_BYTES {
                    assert_eq!(
                        stats.declined(TuningDecline::Memory),
                        1,
                        "{mode:?}: {stats:?}"
                    );
                    assert_eq!(stats.trial_runs(), 0);
                    assert_eq!(runs(&rig), produced, "only production launches");
                    assert_eq!(
                        rig.probe.count(|probe| &probe.kernel_calls),
                        0,
                        "no private source launches"
                    );
                    assert_eq!(
                        rig.state.downloads.load(Ordering::SeqCst),
                        downloads,
                        "no private observation"
                    );
                    if mode == TuningMode::Explicit {
                        assert_eq!(
                            rig.runtime.memory_diagnostics().peak_charged,
                            before,
                            "early refusal leaves peak charge unchanged"
                        );
                    }
                } else {
                    assert!(stats.trial_runs() > 0 && stats.validated() > 0, "{stats:?}");
                    assert_eq!(stats.declined(TuningDecline::Memory), 0);
                    assert!(rig.probe.count(|probe| &probe.kernel_calls) > 0);
                    assert!(rig.state.downloads.load(Ordering::SeqCst) > downloads);
                    assert!(
                        rig.runtime.memory_diagnostics().peak_charged
                            <= before + allowance as usize
                    );
                }

                let output = production.unwrap_or_else(|| compiled.apply(&[&x, &y, &z]).unwrap());
                assert_eq!(
                    bits(&rig.runtime, &output[0]),
                    unfused(&rig.runtime, [&x, &y, &z])
                );
            });
        }
    }
}

#[test]
fn evicting_the_artifact_during_a_trial_keeps_the_entry_alive_until_the_last_owner() {
    let rig = rig(policy());
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        let (runtime, probe) = (rig.runtime.clone(), Arc::clone(&rig.probe));
        let evicted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = Arc::clone(&evicted);

        // The first trial launch's completion wait: another definition evicts the artifact
        // from the one-entry cache while the trial is unretired.
        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let before = runtime.plan_cache_stats().evictions;
                let mut builder = train_station::plan::Fusion::builder(&runtime);
                let slots: Vec<_> = (0..2)
                    .map(|_| {
                        builder
                            .input_dimensions(
                                (train_station::F32_DTYPE.identity(), FOREIGN),
                                &[train_station::plan::Dimension::Runtime(0)],
                            )
                            .unwrap()
                    })
                    .collect();
                let product = builder.operation(train_station::ops::Mul, &slots).unwrap()[0];
                drop(
                    runtime
                        .compile(&builder.finish(&[product]).unwrap(), served(1))
                        .unwrap(),
                );
                assert!(runtime.plan_cache_stats().evictions > before, "evicted");
                assert_eq!(probe.count(|probe| &probe.dropped), 0, "alive mid-trial");
                seen.store(true, Ordering::SeqCst);
            }))
        });

        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        assert!(
            evicted.load(Ordering::SeqCst),
            "the window ran inside a trial"
        );
        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            stats.measured() + stats.inconclusive(),
            1,
            "the trial completed: {stats:?}"
        );
        if verdicts_checked() {
            assert_eq!(stats.measured(), 1, "{stats:?}");
        }
        assert_eq!(rig.probe.count(|probe| &probe.dropped), 0);

        drop(compiled);
        assert_eq!(
            rig.probe.count(|probe| &probe.dropped),
            1,
            "freed exactly once"
        );
    });

    assert_eq!(rig.probe.count(|probe| &probe.dropped), 1);
}

#[test]
fn a_post_launch_failure_in_a_trial_is_terminal_never_replayed_and_leaves_production_correct() {
    let rig = rig(policy());
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);

        rig.probe.fail_wait.store(true, Ordering::SeqCst);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            runs(&rig),
            1,
            "the incumbent trial ran once and was not replayed"
        );
        assert_eq!((stats.trial_failures(), stats.measured()), (1, 0));
        assert_eq!(stats.payback(), None);

        rig.probe.fail_wait.store(false, Ordering::SeqCst);
        let [x, y, z] = operands(&rig, 96, 1);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();

        assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), 0, "analytical");
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );
    });
}

#[test]
fn production_adds_no_host_synchronization_or_sampling_to_a_measured_device_record() {
    // A one-hit stale period would sample every call of a host record.
    let rig = rig(policy().with_stale_period(1));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let (waits, launches, trials) = (
            rig.probe.count(|probe| &probe.waits),
            runs(&rig),
            rig.runtime.tuning_stats().trial_runs(),
        );

        for round in 0..12 {
            let [x, y, z] = operands(&rig, 96, round);
            compiled.apply(&[&x, &y, &z]).unwrap();
        }

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            rig.probe.count(|probe| &probe.waits) - waits,
            12,
            "one wait per call"
        );
        assert_eq!(runs(&rig) - launches, 12);
        assert_eq!(
            stats.stale_marks(),
            0,
            "no sampled drift for a device record"
        );
        assert_eq!(stats.trial_runs(), trials);
    });
}

#[test]
fn automatic_tuning_steps_after_production_publishes_and_then_serves_the_winner() {
    let rig = rig(policy()
        .with_mode(TuningMode::Automatic)
        .with_minimum_reuse(2));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let mut produced = 0;

        for round in 0..400 {
            let [x, y, z] = operands(&rig, 96, round);
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            produced += 1;
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z]),
                "production stays correct while trials step, call {produced}"
            );
            let stats = rig.runtime.tuning_stats();
            if stats.measured() + stats.inconclusive() > 0 {
                break;
            }
        }

        let stats = rig.runtime.tuning_stats();
        assert_eq!(stats.measured() + stats.inconclusive(), 1, "{stats:?}");

        let [x, y, z] = operands(&rig, 96, 999);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );
        if verdicts_checked() {
            assert_eq!(stats.measured(), 1, "{stats:?}");
            assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), 2);
        }
        assert!(
            matches!(
                compiled.report().unwrap().variants()[0].producer(),
                Producer::Generator(identity) if identity.name == IDENTITY.name
            ),
            "the tuned variant is the generated one"
        );
        assert_eq!(compiled.report().unwrap().variants().len(), 1);
    });
}

#[test]
fn small_calls_below_the_work_gate_never_start_automatic_device_trials() {
    let defaults = TuningPolicy::DEFAULT;
    let rig = rig(policy()
        .with_mode(TuningMode::Automatic)
        .with_minimum_reuse(1)
        .with_gate_issued_bytes(defaults.gate_issued_bytes())
        .with_gate_flops(defaults.gate_flops()));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);

        for round in 0..16 {
            let [x, y, z] = operands(&rig, 64, round);
            compiled.apply(&[&x, &y, &z]).unwrap();
        }

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            (stats.sessions(), stats.trial_runs(), stats.hits()),
            (0, 0, 0)
        );
        assert_eq!(runs(&rig), 16);
    });
}

#[test]
fn an_entry_whose_schedules_are_not_replayable_is_declined_and_never_tuned() {
    // One opaque schedule: its configuration is not marked replayable.
    let rig = tuned_fixture(1, 1, Some(policy()));
    rig.runtime.enter(|| {
        let compiled = compiled(&rig, 1);
        let [x, y, z] = operands(&rig, 96, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();
        let stats = rig.runtime.tuning_stats();
        assert_eq!(stats.declined(TuningDecline::NotReplayable), 1);
        assert_eq!((stats.trial_runs(), stats.measured()), (0, 0));
        assert_eq!(runs(&rig), 0, "nothing was replayed");
    });
}
