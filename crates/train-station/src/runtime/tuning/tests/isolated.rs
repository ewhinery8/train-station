//! Trials against a real executor: yielding, slots, grants, concurrency and timeout
//! drain. Each case runs in its own process, on a fixed CPU set, under a deadline.

#![cfg(feature = "parallel")]

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use super::super::trial::{PEAK, TrialSlot};
use crate::kernel::SelectionKind;
use crate::runtime::{
    CpuExecutionOptions, CpuExecutor,
    tests::executor_tests::support::{deadline, isolate, isolated},
    tuning::tests::kit_tests_support::{
        BASE, FAST, ProbeProvider, TEAM2, eager, last, probe, runtime_shared, tune,
    },
};

const NUMEL: usize = 64;

fn executor(workers: u32) -> Arc<CpuExecutor> {
    Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(workers))
            .expect("executor"),
    )
}

#[test]
fn waiting_production_work_makes_every_step_yield() {
    const PROBE: &str = "t77_yield";
    const EXACT: &str =
        "runtime::tuning::tests::isolated::waiting_production_work_makes_every_step_yield";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1"));
        return;
    }

    deadline(30_000, || {
        let shared = executor(2);
        let runtime = runtime_shared(
            ProbeProvider::new(vec![BASE, FAST]),
            eager(),
            (Arc::clone(&shared), None),
        );

        let held = std::sync::Barrier::new(2);
        let entered = std::sync::atomic::AtomicUsize::new(0);

        thread::scope(|scope| {
            // The owner holds one permit, a holder the other, a waiter wants both.
            shared
                .scoped(1, |_| {
                    scope.spawn(|| {
                        shared
                            .scoped(1, |_| {
                                entered.fetch_add(1, Ordering::AcqRel);
                                held.wait();
                            })
                            .expect("holder");
                    });
                    while entered.load(Ordering::Acquire) == 0 {
                        thread::yield_now();
                    }
                    scope.spawn(|| {
                        shared.scoped(2, |_| {}).expect("waiter");
                    });
                    while !shared.production_waiting() {
                        thread::sleep(Duration::from_millis(5));
                    }
                    for _ in 0..30 {
                        probe::<0>(&runtime, NUMEL);
                    }
                    let stats = runtime.tuning_stats();
                    assert_eq!(stats.sessions(), 1);
                    assert!(stats.yielded() >= 10, "yielded {}", stats.yielded());
                    assert_eq!(
                        stats.trial_runs(),
                        0,
                        "production work waiting runs no trial"
                    );
                    held.wait();
                })
                .expect("owner grant");
        });
        tune(&runtime, NUMEL, 200);
        assert_eq!(
            runtime.tuning_stats().measured(),
            1,
            "trials resume once it is served"
        );
    });
}

#[test]
fn a_denied_slot_skips_the_step_and_a_free_slot_resumes_it() {
    const PROBE: &str = "t77_slot";
    const EXACT: &str =
        "runtime::tuning::tests::isolated::a_denied_slot_skips_the_step_and_a_free_slot_resumes_it";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    deadline(30_000, || {
        let shared = executor(4);
        let runtime = runtime_shared(
            ProbeProvider::new(vec![BASE, FAST]),
            eager(),
            (Arc::clone(&shared), None),
        );
        let prepared = runtime_shared(
            ProbeProvider::new(vec![BASE, FAST]),
            eager().with_mode(super::super::TuningMode::Explicit),
            (shared, None),
        );

        let cap = TrialSlot::cap();
        assert_eq!(cap, CpuExecutor::process_capacity() / 4);
        let held: Vec<_> = std::iter::from_fn(TrialSlot::try_acquire).collect();
        assert_eq!(held.len(), cap);

        prepared.enter(|| {
            let input = crate::Tensor::from_slice(&vec![1.0f32; NUMEL]).unwrap();
            let output = input
                .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
                .unwrap();
            prepared
                .prepare(&output.executable().unwrap(), &[&input])
                .unwrap();
        });

        assert_eq!(
            prepared.tuning_stats().trial_runs(),
            0,
            "no first reference without a slot"
        );
        assert!(prepared.tuning_stats().slot_denied() > 0);
        assert_eq!(prepared.tuning().scratch_held.get(), 0);
        assert_eq!(TrialSlot::held(), cap, "only the original holders remain");

        for _ in 0..30 {
            probe::<0>(&runtime, NUMEL);
        }
        let stats = runtime.tuning_stats();
        assert!(stats.slot_denied() >= 10, "denied {}", stats.slot_denied());
        assert_eq!(stats.trial_runs(), 0);
        drop(held);
        assert_eq!(TrialSlot::held(), 0);

        tune(&runtime, NUMEL, 200);
        assert_eq!(runtime.tuning_stats().measured(), 1);
        assert_eq!(TrialSlot::held(), 0, "every slot released");
    });
}

#[test]
fn a_smaller_grant_uses_the_measured_ladder_and_a_smaller_capacity_stays_small() {
    const PROBE: &str = "t77_grant";
    const EXACT: &str = "runtime::tuning::tests::isolated::a_smaller_grant_uses_the_measured_ladder_and_a_smaller_capacity_stays_small";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    deadline(30_000, || {
        let shared = executor(4);
        let provider = ProbeProvider::new(vec![BASE, FAST, TEAM2]);
        let widest = Arc::clone(&provider.widest);
        let runtime = runtime_shared(provider, eager(), (Arc::clone(&shared), None));

        tune(&runtime, NUMEL, 200);
        assert_eq!(
            widest.load(Ordering::Acquire),
            2,
            "the two-worker schedule ran as a trial"
        );
        let path = last(&probe::<0>(&runtime, NUMEL));
        assert_eq!(path.configuration().name(), "probe-team2");
        assert_eq!(path.selection(), SelectionKind::Measured);

        // A grant of one worker cannot run the team schedule: the measured one-worker
        // schedule of the record stands in for the analytical fallback.
        shared
            .scoped(1, |_| {
                let inside = last(&probe::<0>(&runtime, NUMEL));
                assert_eq!(inside.configuration().name(), "probe-fast");
                assert_eq!(inside.selection(), SelectionKind::Measured);
            })
            .expect("one-worker grant");
        assert_eq!(runtime.tuning_stats().ladder_fallbacks(), 1);

        // A smaller capacity re-keys the call: no run uses more than one worker.
        shared.set_capacity(1).expect("capacity");
        widest.store(0, Ordering::Release);
        tune(&runtime, NUMEL, 200);
        for _ in 0..10 {
            probe::<0>(&runtime, NUMEL);
        }

        assert!(
            widest.load(Ordering::Acquire) <= 1,
            "widest {}",
            widest.load(Ordering::Acquire)
        );
    });
}

#[test]
fn concurrent_owners_respect_the_slot_cap_and_their_client_limits() {
    const PROBE: &str = "t77_owners";
    const EXACT: &str = "runtime::tuning::tests::isolated::concurrent_owners_respect_the_slot_cap_and_their_client_limits";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    deadline(60_000, || {
        let shared = executor(4);
        PEAK.store(0, Ordering::Release);

        let widths: Vec<_> = thread::scope(|scope| {
            let owners: Vec<_> = (0..4)
                .map(|owner| {
                    let shared = Arc::clone(&shared);
                    scope.spawn(move || {
                        let provider = ProbeProvider::new(vec![BASE, FAST, TEAM2]);
                        let widest = Arc::clone(&provider.widest);
                        let limit = (owner % 2 == 0).then_some(1);
                        let runtime = runtime_shared(provider, eager(), (shared, limit));

                        crate::runtime::tuning::tests::trial_hooks::script_cost(|_| {
                            assert!(TrialSlot::held() > 0, "including the first reference");
                            0
                        });

                        runtime.enter(|| {
                            let input = crate::Tensor::from_slice(&vec![1.0f32; NUMEL]).unwrap();
                            let output = input
                                .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
                                .unwrap();
                            runtime
                                .prepare(&output.executable().unwrap(), &[&input])
                                .unwrap();
                        });

                        assert_eq!(runtime.tuning().scratch_held.get(), 0);
                        assert!(runtime.tuning().scratch_peak.get() > 0);
                        assert!(
                            runtime.tuning().scratch_peak.get()
                                <= runtime.tuning_policy().scratch_bytes()
                        );

                        // Owners share a single slot, so how many calls a session needs
                        // depends on the schedule: wait for it, not for a call count.
                        let patience = std::time::Instant::now();
                        while runtime.tuning_stats().measured()
                            + runtime.tuning_stats().inconclusive()
                            == 0
                            && patience.elapsed() < Duration::from_secs(20)
                        {
                            probe::<0>(&runtime, NUMEL);
                        }

                        for _ in 0..20 {
                            probe::<0>(&runtime, NUMEL);
                        }

                        let stats = runtime.tuning_stats();
                        crate::runtime::tuning::tests::trial_hooks::clear();
                        assert!(
                            stats.measured() + stats.inconclusive() >= 1,
                            "owner {owner}: {stats:?}"
                        );

                        (limit, widest.load(Ordering::Acquire))
                    })
                })
                .collect();
            owners
                .into_iter()
                .map(|owner| owner.join().expect("owner"))
                .collect()
        });

        assert!(PEAK.load(Ordering::Acquire) <= TrialSlot::cap());
        assert!(PEAK.load(Ordering::Acquire) >= 1);
        for (limit, widest) in widths {
            assert!(
                limit.is_none_or(|limit| widest <= limit),
                "limited client ran {widest} workers"
            );
        }

        assert_eq!(TrialSlot::held(), 0);
        assert_eq!(CpuExecutor::process_active(), 0);
    });
}

#[test]
fn compiled_reference_reservations_return_after_failure_timeout_and_unwind() {
    const PROBE: &str = "j4_reference_release";
    const EXACT: &str = "runtime::tuning::tests::isolated::compiled_reference_reservations_return_after_failure_timeout_and_unwind";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    deadline(30_000, || {
        for stop in ["failure", "timeout", "unwind"] {
            let mut policy = eager().with_mode(super::super::TuningMode::Explicit);
            if stop == "timeout" {
                policy = policy.with_trial_ceiling(Duration::from_nanos(1));
            }

            let (runtime, counts, executable) =
                crate::runtime::tuning::tests::reference_tests_support::fixture(policy);

            runtime.enter(|| {
                let input = crate::Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
                counts
                    .fail_source
                    .store(stop == "failure", Ordering::Relaxed);

                if stop == "unwind" {
                    crate::runtime::tuning::tests::trial_hooks::script_cost(|_| {
                        panic!("injected reference unwind")
                    });
                } else {
                    crate::runtime::tuning::tests::trial_hooks::script_cost(|_| 1000);
                }

                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    runtime.prepare(&executable, &[&input]).unwrap();
                }));

                assert_eq!(result.is_err(), stop == "unwind");
                assert_eq!(runtime.tuning().scratch_held.get(), 0, "{stop}");
                assert_eq!(TrialSlot::held(), 0, "{stop}");
                assert!(runtime.tuning().scratch_peak.get() <= policy.scratch_bytes());

                if stop == "timeout" {
                    assert_eq!(
                        runtime
                            .tuning_stats()
                            .declined(super::super::TuningDecline::TooLong),
                        1
                    );
                }

                counts.fail_source.store(false, Ordering::Relaxed);
                crate::runtime::tuning::tests::trial_hooks::clear();
                runtime.clear_tuning_records();
                let before = counts.runs[0].load(Ordering::Relaxed);
                runtime.prepare(&executable, &[&input]).unwrap();

                assert!(
                    counts.runs[0].load(Ordering::Relaxed) > before,
                    "resumed after {stop}"
                );
                assert_eq!(runtime.tuning().scratch_held.get(), 0);
                assert_eq!(TrialSlot::held(), 0);
            });
        }
    });
}

#[test]
fn a_timeout_stops_new_submissions_and_drains_the_live_team() {
    const PROBE: &str = "t77_drain";
    const EXACT: &str = "runtime::tuning::tests::isolated::a_timeout_stops_new_submissions_and_drains_the_live_team";

    if !isolated(PROBE) {
        isolate(PROBE, EXACT, Some("0,1,2,3"));
        return;
    }

    deadline(30_000, || {
        let policy = eager()
            .with_trial_ceiling(Duration::from_nanos(1500))
            .with_session_budget(Duration::from_nanos(6000));
        let provider = ProbeProvider::new(vec![BASE, TEAM2]);
        let widest = Arc::clone(&provider.widest);
        let runtime = runtime_shared(provider, policy, (executor(4), None));

        tune(&runtime, NUMEL, 100);
        let stats = runtime.tuning_stats();
        assert_eq!((stats.timed_out(), stats.inconclusive()), (1, 1));
        assert_eq!(
            widest.load(Ordering::Acquire),
            2,
            "a team was live during the session"
        );

        let runs = stats.trial_runs();
        for _ in 0..20 {
            probe::<0>(&runtime, NUMEL);
        }
        assert_eq!(
            runtime.tuning_stats().trial_runs(),
            runs,
            "nothing is submitted after the stop"
        );
        assert_eq!(
            CpuExecutor::process_active(),
            0,
            "no admitted worker remains"
        );
        assert_eq!(TrialSlot::held(), 0);
        assert_eq!(
            runtime.memory_stats().requested_live_bytes(),
            0,
            "pool blocks returned"
        );
    });
}
