//! Tiled regions as tuning subjects: the plan's finite list, sessions, hits, faults.
//! Every case needs a worker team to differ from the serial schedule.

#![cfg(feature = "parallel")]

use super::super::TuningDecline;
use crate::kernel::SelectionKind;
use crate::runtime::tuning::tests::subject_kit_tests_support::{
    ANY, alone, fused, gentle, oracle, run, script, script_second, tuned, unscript, until_concluded,
};

const COUNT: usize = 1 << 16;

/// The analytical schedule and another of the plan's list that differs in team or tile.
fn pair_of(executable: &crate::plan::Executable) -> Option<((u32, u32), (u32, u32))> {
    let first = executable.plan().configuration();
    let other = executable
        .plan()
        .tiled_configurations()
        .iter()
        .find(|configuration| {
            (configuration.workers(), configuration.tile_n()) != (first.workers(), first.tile_n())
        })?;
    Some((
        (first.workers(), u32::from(first.tile_n())),
        (other.workers(), u32::from(other.tile_n())),
    ))
}

#[test]
fn the_plan_list_keeps_the_analytical_choice_and_adds_teams_only_when_tuning() {
    let plain = crate::runtime::tuning::tests::subject_kit_tests_support::untuned();
    let tuned = tuned(gentle());
    let (analytical, extended) = (fused(&plain, COUNT), fused(&tuned, COUNT));
    assert_eq!(
        analytical.plan().configuration(),
        extended.plan().configuration(),
        "the analytical choice does not move"
    );

    let seed = analytical.plan().tiled_configurations();
    let list = extended.plan().tiled_configurations();
    assert!(list.len() >= seed.len());
    assert!(
        list.iter().take(seed.len()).eq(seed.iter()),
        "the analytical list stays a prefix"
    );
    assert!(
        seed.iter()
            .all(|configuration| configuration.workers() <= 4),
        "the default enumeration never exceeds four workers"
    );

    for (index, configuration) in list.iter().enumerate() {
        assert!(configuration.replay(), "{index}");
    }
}

#[test]
fn a_tiled_session_finds_the_scripted_winner_and_a_hit_reruns_it_without_trials() {
    alone(
        "tests::tiled::a_tiled_session_finds_the_scripted_winner_and_a_hit_reruns_it_without_trials",
        || {
            let runtime = tuned(gentle());
            let executable = fused(&runtime, COUNT);
            let (incumbent, other) =
                pair_of(&executable).expect("the plan list offers a second schedule");

            assert_eq!(
                (
                    executable.plan().configuration().workers(),
                    u32::from(executable.plan().configuration().tile_n())
                ),
                incumbent
            );

            script((ANY, other.0, other.1), None);
            let expected = oracle(COUNT);
            let calls = until_concluded(&runtime, 200, || {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            });

            assert!(calls < 200, "a session concludes within its pair bound");
            let stats = runtime.tuning_stats();
            assert_eq!((stats.sessions(), stats.measured()), (1, 1), "{stats:?}");
            assert_eq!(stats.quarantined(), 0);
            let trials = stats.trial_runs();
            runtime.clear_selected_paths();

            for _ in 0..12 {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            }

            let paths: Vec<_> = runtime
                .selected_paths()
                .into_iter()
                .filter(|path| path.name == "interpreted_tile")
                .collect();
            assert_eq!(paths.len(), 12);
            for path in &paths {
                assert_eq!(path.selection(), SelectionKind::Measured);
                assert_eq!(
                    (path.workers(), u32::from(path.tile_n())),
                    other,
                    "the measured winner runs"
                );
            }
            assert_eq!(
                runtime.tuning_stats().trial_runs(),
                trials,
                "a hit never retimes"
            );
            assert!(runtime.tuning_stats().hits() >= 12);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

            unscript();
        },
    );
}

#[test]
fn a_tiled_schedule_that_writes_a_wrong_bit_is_quarantined_and_never_published() {
    alone(
        "tests::tiled::a_tiled_schedule_that_writes_a_wrong_bit_is_quarantined_and_never_published",
        || {
            let runtime = tuned(gentle());
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");

            script((ANY, other.0, other.1), Some((ANY, other.0, other.1)));
            let expected = oracle(COUNT);
            until_concluded(&runtime, 200, || {
                assert_eq!(
                    run(&runtime, &executable, COUNT),
                    expected,
                    "published bits are always the incumbent's"
                );
            });

            let stats = runtime.tuning_stats();
            assert!(stats.quarantined() >= 1, "{stats:?}");
            assert_eq!(stats.measured(), 0, "the planted fault never wins");
            let diagnostics = runtime.tuning_diagnostics();
            assert!(!diagnostics.is_empty());
            assert_eq!(
                diagnostics[0].reason(),
                crate::runtime::QuarantineReason::WrongBits
            );

            for _ in 0..4 {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            }

            unscript();
        },
    );
}

#[test]
fn a_tiled_timeout_stops_new_submissions_and_returns_every_block() {
    alone(
        "tests::tiled::a_tiled_timeout_stops_new_submissions_and_returns_every_block",
        || {
            let policy = gentle()
                .with_trial_ceiling(std::time::Duration::from_nanos(2000))
                .with_session_budget(std::time::Duration::from_nanos(2500));
            let runtime = tuned(policy);
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");
            script((ANY, other.0, other.1), None);
            let expected = oracle(COUNT);

            until_concluded(&runtime, 100, || {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            });

            let stats = runtime.tuning_stats();
            assert_eq!(stats.timed_out(), 1, "{stats:?}");
            assert_eq!(
                stats.measured(),
                0,
                "evidence cut short never promotes a winner"
            );

            let runs = stats.trial_runs();
            for _ in 0..6 {
                run(&runtime, &executable, COUNT);
            }
            assert_eq!(
                runtime.tuning_stats().trial_runs(),
                runs,
                "no submission follows the timeout"
            );
            assert_eq!(crate::runtime::CpuExecutor::process_active(), 0);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

            unscript();
        },
    );
}

#[test]
fn a_gradient_recorded_tiled_call_is_never_replayed() {
    let runtime = tuned(gentle());
    let executable = fused(&runtime, COUNT);

    runtime.enter(|| {
        for _ in 0..24 {
            let (x, y, z) =
                crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
            let x = x.requires_grad(true).expect("leaf");
            let out = executable.run(&runtime, &[&x, &y, &z]).expect("run");
            out[0].eval().expect("eval");
        }
    });

    let stats = runtime.tuning_stats();
    for record in runtime.tuning().table.borrow().records() {
        let kind = u64::from_le_bytes(record.key[8..16].try_into().expect("kind word"));
        assert_eq!(
            kind, 0,
            "only untracked single operations may have a record"
        );
    }
    assert!(
        stats.declined(TuningDecline::TrackedInputs) >= 1,
        "{stats:?}"
    );
}

#[test]
fn a_record_whose_winner_is_not_in_the_plan_list_is_ignored() {
    alone(
        "tests::tiled::a_record_whose_winner_is_not_in_the_plan_list_is_ignored",
        || {
            let runtime = tuned(gentle());
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");

            script((ANY, other.0, other.1), None);
            let expected = oracle(COUNT);

            until_concluded(&runtime, 200, || {
                run(&runtime, &executable, COUNT);
            });
            unscript();

            let state = runtime.tuning();
            let mut records =
                crate::runtime::tuning::tests::subject_kit_tests_support::take_records(state);
            assert_eq!(records.len(), 1);

            // A schedule of another plan: a single-operation add, which has no scratch frame here.
            let alien = {
                let plain = fused(&runtime, 1 << 12);
                plain.plan().configuration()
            };

            let list = executable.plan().tiled_configurations().to_vec();
            let mut forged = alien;
            if list
                .iter()
                .any(|entry| entry.parameters() == forged.parameters())
            {
                forged = crate::kernel::KernelConfiguration::OPAQUE;
            }

            records[0].winner.configuration = forged;
            state.store(records.remove(0));
            runtime.clear_selected_paths();

            assert_eq!(run(&runtime, &executable, COUNT), expected);
            let stats = runtime.tuning_stats();
            assert_eq!(stats.unlisted(), 1, "{stats:?}");

            let path = runtime
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "interpreted_tile")
                .expect("a tiled path");
            assert_eq!(path.selection(), SelectionKind::Analytical);
            assert_eq!(
                (path.workers(), path.tile_n()),
                (
                    executable.plan().configuration().workers(),
                    executable.plan().configuration().tile_n()
                ),
                "the analytical schedule runs"
            );
        },
    );
}

#[test]
fn evicting_the_record_with_a_live_executable_keeps_results_and_blocks_intact() {
    alone(
        "tests::tiled::evicting_the_record_with_a_live_executable_keeps_results_and_blocks_intact",
        || {
            let policy = gentle().with_record_entries(4);
            let runtime = tuned(policy);
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");

            script((ANY, other.0, other.1), None);
            let expected = oracle(COUNT);

            until_concluded(&runtime, 200, || {
                run(&runtime, &executable, COUNT);
            });
            unscript();

            let state = runtime.tuning();
            let filler = |index: u8| {
                let mut key = vec![index; 9];
                key.push(0xee);
                super::super::record::Record::new(
                    super::super::subject::fingerprint_of(&key),
                    key.into(),
                    super::super::record::Candidate::SOURCE,
                )
            };

            for index in 0..12 {
                state.store(filler(index));
            }

            assert!(runtime.tuning_stats().evictions() >= 1);

            for _ in 0..3 {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            }
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn explicit_preparation_publishes_a_tiled_record_that_fresh_inputs_then_use() {
    alone(
        "tests::tiled::explicit_preparation_publishes_a_tiled_record_that_fresh_inputs_then_use",
        || {
            let runtime = tuned(gentle().with_mode(super::super::TuningMode::Explicit));
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");

            script((ANY, other.0, other.1), None);

            runtime.enter(|| {
                let (x, y, z) =
                    crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
                runtime
                    .prepare(&executable, &[&x, &y, &z])
                    .expect("prepare");
            });

            unscript();
            let stats = runtime.tuning_stats();
            assert_eq!((stats.sessions(), stats.measured()), (1, 1), "{stats:?}");
            let trials = stats.trial_runs();

            runtime.clear_selected_paths();
            assert_eq!(run(&runtime, &executable, COUNT), oracle(COUNT));

            let path = runtime
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "interpreted_tile")
                .expect("tiled path");
            assert_eq!(path.selection(), SelectionKind::Measured);
            assert_eq!((path.workers(), u32::from(path.tile_n())), other);
            assert_eq!(runtime.tuning_stats().trial_runs(), trials);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn a_smaller_capacity_keeps_the_bits_and_runs_a_schedule_of_the_list() {
    alone(
        "tests::tiled::a_smaller_capacity_keeps_the_bits_and_runs_a_schedule_of_the_list",
        || {
            let runtime = tuned(gentle());
            let executable = fused(&runtime, COUNT);
            let (_, other) = pair_of(&executable).expect("the plan list offers a second schedule");

            script((ANY, other.0, other.1), None);
            let expected = oracle(COUNT);

            until_concluded(&runtime, 200, || {
                run(&runtime, &executable, COUNT);
            });
            unscript();

            assert_eq!(runtime.tuning_stats().measured(), 1);
            runtime.cpu_executor().set_capacity(1).expect("capacity");
            runtime.clear_selected_paths();

            for _ in 0..3 {
                assert_eq!(run(&runtime, &executable, COUNT), expected);
            }
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

            for path in runtime.selected_paths() {
                assert!(path.workers() <= 1, "{path:?}");
            }
        },
    );
}

#[test]
fn a_measured_team_that_does_not_fit_the_grant_falls_back_to_the_measured_serial_schedule() {
    // The second two-worker tile is an AVX2 schedule; ARM64 hosts list fewer.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    alone(
        "tests::tiled::a_measured_team_that_does_not_fit_the_grant_falls_back_to_the_measured_serial_schedule",
        || {
            let runtime = tuned(gentle());
            let executable = fused(&runtime, COUNT);
            let incumbent = executable.plan().configuration();
            let list = executable.plan().tiled_configurations().to_vec();
            // A host whose L1 fits only 512-element tiles lists one two-worker schedule.
            let Some(team) = list
                .iter()
                .find(|entry| entry.workers() == 2 && entry.parameters() != incumbent.parameters())
            else {
                return;
            };
            let serial = list
                .iter()
                .find(|entry| entry.workers() == 1 && entry.parameters() != incumbent.parameters())
                .expect("a serial schedule");

            script_second(
                (ANY, team.workers(), u32::from(team.tile_n())),
                (ANY, 1, u32::from(serial.tile_n())),
            );

            let expected = oracle(COUNT);

            until_concluded(&runtime, 300, || {
                run(&runtime, &executable, COUNT);
            });
            unscript();
            assert_eq!(runtime.tuning_stats().measured(), 1);

            // One permit held by the caller makes every nested production grant serial
            // without changing the client limit, so the plan stays current.
            runtime.clear_selected_paths();
            let before = runtime.tuning_stats().ladder_fallbacks();
            runtime
                .cpu_executor()
                .scoped(1, |_| {
                    for _ in 0..3 {
                        assert_eq!(run(&runtime, &executable, COUNT), expected);
                    }
                })
                .expect("grant");

            assert!(
                runtime.tuning_stats().ladder_fallbacks() >= before + 3,
                "{:?}",
                runtime.tuning_stats()
            );

            for path in runtime.selected_paths() {
                assert_eq!(path.workers(), 1);
                assert_eq!(u32::from(path.tile_n()), u32::from(serial.tile_n()));
            }
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn caller_only_with_tuning_lists_and_runs_serial_schedules_without_helpers() {
    alone(
        "tests::tiled::caller_only_with_tuning_lists_and_runs_serial_schedules_without_helpers",
        || {
            let shared = std::sync::Arc::new(
                crate::runtime::CpuExecutor::try_new(
                    crate::runtime::CpuExecutionOptions::new().with_max_workers(2),
                )
                .expect("executor"),
            );

            shared
                .scoped(2, |grant| grant.run(|_| {}).expect("helper team"))
                .expect("helpers");
            assert!(shared.started_worker_count() > 0, "helpers must exist");
            let before = shared.helper_activity();

            let runtime = crate::Runtime::builder()
                .tuning(gentle().with_mode(super::super::TuningMode::Automatic))
                .tuning_clock(crate::runtime::tuning::tests::kit_tests_support::fake_clock)
                .cpu_executor(std::sync::Arc::clone(&shared))
                .cpu_execution(
                    crate::runtime::CpuExecutionOptions::new()
                        .with_max_workers(2)
                        .with_threading(crate::runtime::CpuThreading::CallerOnly),
                )
                .dispatch_trace_limit(64)
                .install(crate::BuiltinCpuProvider)
                .expect("builtin")
                .build()
                .expect("runtime");

            let executable = fused(&runtime, COUNT);
            let plan = executable.plan();
            assert_eq!(plan.configuration().workers(), 1);
            assert!(
                plan.tiled_configurations()
                    .iter()
                    .all(|configuration| configuration.workers() == 1),
                "a caller-only client is offered no team schedule"
            );

            runtime.enter(|| {
                let (x, y, z) =
                    crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
                runtime
                    .prepare(&executable, &[&x, &y, &z])
                    .expect("prepare");
            });

            for _ in 0..6 {
                assert_eq!(run(&runtime, &executable, COUNT), oracle(COUNT));
            }

            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .all(|path| path.workers() == 1)
            );
            assert_eq!(shared.helper_activity(), before);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}
