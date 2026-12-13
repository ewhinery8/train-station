//! The tuning-trial worker ceiling: narrow-only, zero clamps to one, and no trial or
//! shortlist entry exceeds it.

use super::super::TuningPolicy;
use super::super::candidates::within_workers;

#[test]
fn the_trial_ceiling_only_narrows_and_zero_clamps_to_one() {
    let policy = TuningPolicy::new();
    assert_eq!(policy.trial_workers(), None, "inherited by default");
    assert_eq!(policy.trial_limit(8), 8);
    let capped = policy.with_trial_workers(Some(2));
    assert_eq!(capped.trial_limit(8), 2);
    assert_eq!(capped.trial_limit(1), 1, "never above the client limit");
    assert_eq!(capped.trial_limit(2), 2);
    let zero = policy.with_trial_workers(Some(0));
    assert_eq!(zero.trial_limit(8), 1, "zero is one worker, not disabled");
    assert!(zero.validate().is_ok());
}

#[test]
fn the_ceiling_drops_team_schedules_and_keeps_the_incumbent_in_place() {
    use super::super::record::Candidate;
    use super::super::subject::{Barren, Order, Proposed};
    use crate::runtime::tuning::tests::kit_tests_support::configuration_with_team;

    let teams = [2, 1, 4, 1, 2];
    let proposed = |incumbent: usize| Proposed {
        candidates: teams
            .iter()
            .enumerate()
            .map(|(index, &workers)| Candidate {
                kernel_index: 0,
                ordinal: index as u8,
                configuration: configuration_with_team(workers, index as u16),
            })
            .collect(),
        incumbent,
        omitted: 1,
        order: Order::Given,
    };

    let kept = within_workers(proposed(3), 1).expect("one-worker schedules remain");
    let ordinals: Vec<_> = kept.candidates.iter().map(|entry| entry.ordinal).collect();
    assert_eq!(ordinals, [1, 3], "only schedules of one worker stay");
    assert_eq!(kept.candidates[kept.incumbent].ordinal, 3);
    assert_eq!(kept.omitted, 4, "dropped schedules count as omitted");

    let all = within_workers(proposed(0), 4).expect("nothing above four");
    assert_eq!(
        (all.candidates.len(), all.incumbent, all.omitted),
        (5, 0, 1)
    );

    let above = within_workers(proposed(2), 2);
    assert!(matches!(above, Err(Barren::NoCandidates { omitted: 5 })));
}

#[test]
fn a_runtime_reports_the_policy_it_was_built_with() {
    let runtime = crate::runtime::tuning::tests::kit_tests_support::runtime_with(
        vec![crate::runtime::tuning::tests::kit_tests_support::BASE],
        crate::runtime::tuning::tests::kit_tests_support::eager().with_trial_workers(Some(3)),
    );
    assert_eq!(runtime.tuning_policy().trial_workers(), Some(3));
    assert_eq!(runtime.tuning().trial_limit(8), 3);
    assert_eq!(runtime.tuning().trial_limit(2), 2);
}

#[test]
fn the_trial_ceiling_changes_live_per_owner_and_a_fork_copies_it() {
    let runtime = crate::runtime::tuning::tests::kit_tests_support::runtime_with(
        vec![crate::runtime::tuning::tests::kit_tests_support::BASE],
        crate::runtime::tuning::tests::kit_tests_support::eager().with_trial_workers(Some(3)),
    );
    runtime.set_trial_workers(Some(1));
    assert_eq!(runtime.tuning_policy().trial_workers(), Some(1));
    assert_eq!(runtime.tuning().trial_limit(8), 1);
    let fork = runtime.fork();
    runtime.set_trial_workers(Some(0));
    assert_eq!(runtime.tuning().trial_limit(8), 1, "zero clamps to one");
    assert_eq!(fork.tuning_policy().trial_workers(), Some(1), "own ceiling");
    runtime.set_trial_workers(None);
    assert_eq!(runtime.tuning().trial_limit(8), 8);
    assert_eq!(fork.tuning().trial_limit(8), 1);
}

#[cfg(feature = "parallel")]
mod team {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use crate::kernel::SelectionKind;
    use crate::runtime::{
        CpuExecutionOptions, CpuExecutor,
        tests::executor_tests::support::{deadline, isolate, isolated},
        tuning::TuningDecline,
        tuning::tests::kit_tests_support::{
            BASE, FAST, ProbeProvider, TEAM2, eager, last, probe, runtime_shared, tune,
        },
    };

    const NUMEL: usize = 64;

    fn executor() -> Arc<CpuExecutor> {
        Arc::new(
            CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
        )
    }

    #[test]
    fn a_ceiling_of_one_keeps_team_schedules_out_of_every_trial() {
        const PROBE: &str = "r0604c_serial";
        const EXACT: &str = "runtime::tuning::tests::trial_workers::team::a_ceiling_of_one_keeps_team_schedules_out_of_every_trial";
        if !isolated(PROBE) {
            isolate(PROBE, EXACT, Some("0,1,2,3"));
            return;
        }
        deadline(30_000, || {
            let provider = ProbeProvider::new(vec![BASE, FAST, TEAM2]);
            let widest = Arc::clone(&provider.widest);
            let policy = eager().with_trial_workers(Some(1));
            let runtime = runtime_shared(provider, policy, (executor(), None));
            tune(&runtime, NUMEL, 200);

            assert_eq!(runtime.tuning_stats().measured(), 1);
            assert_eq!(widest.load(Ordering::Acquire), 1, "no trial team above one");

            let path = last(&probe::<0>(&runtime, NUMEL));
            assert_eq!(path.configuration().name(), "probe-fast");
            assert_eq!(path.selection(), SelectionKind::Measured);
        });
    }

    #[test]
    fn a_ceiling_at_the_team_size_still_trials_the_team_schedule() {
        const PROBE: &str = "r0604c_team";
        const EXACT: &str = "runtime::tuning::tests::trial_workers::team::a_ceiling_at_the_team_size_still_trials_the_team_schedule";
        if !isolated(PROBE) {
            isolate(PROBE, EXACT, Some("0,1,2,3"));
            return;
        }
        deadline(30_000, || {
            let provider = ProbeProvider::new(vec![BASE, FAST, TEAM2]);
            let widest = Arc::clone(&provider.widest);
            let policy = eager().with_trial_workers(Some(2));
            let runtime = runtime_shared(provider, policy, (executor(), None));
            tune(&runtime, NUMEL, 200);
            assert_eq!(widest.load(Ordering::Acquire), 2);
            let path = last(&probe::<0>(&runtime, NUMEL));
            assert_eq!(path.configuration().name(), "probe-team2");
        });
    }

    #[test]
    fn an_incumbent_above_the_ceiling_declines_tuning_and_runs_analytically() {
        const PROBE: &str = "r0604c_incumbent";
        const EXACT: &str = "runtime::tuning::tests::trial_workers::team::an_incumbent_above_the_ceiling_declines_tuning_and_runs_analytically";
        if !isolated(PROBE) {
            isolate(PROBE, EXACT, Some("0,1,2,3"));
            return;
        }
        deadline(30_000, || {
            let provider = ProbeProvider::new(vec![TEAM2, BASE]);
            let policy = eager().with_trial_workers(Some(1));
            let runtime = runtime_shared(provider, policy, (executor(), None));

            for _ in 0..20 {
                probe::<0>(&runtime, NUMEL);
            }

            let stats = runtime.tuning_stats();
            assert!(
                stats.declined(TuningDecline::NoCandidates) >= 1,
                "{stats:?}"
            );
            assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0));

            let path = last(&probe::<0>(&runtime, NUMEL));
            assert_eq!(path.selection(), SelectionKind::Analytical);
        });
    }

    #[test]
    fn a_ceiling_below_the_tiled_incumbent_declines_before_any_trial() {
        use crate::runtime::tuning::tests::subject_kit_tests_support::{
            alone, fused, gentle, oracle, run, tuned,
        };
        const COUNT: usize = 1 << 16;
        alone(
            "tests::trial_workers::team::a_ceiling_below_the_tiled_incumbent_declines_before_any_trial",
            || {
                let runtime = tuned(gentle().with_trial_workers(Some(1)));
                let executable = fused(&runtime, COUNT);
                let teams: Vec<_> = executable
                    .plan()
                    .tiled_configurations()
                    .iter()
                    .map(|configuration| configuration.workers())
                    .collect();

                assert_eq!(executable.plan().configuration().workers(), 2);
                assert!(teams.contains(&1), "a serial schedule is listed");

                let expected = oracle(COUNT);

                for _ in 0..40 {
                    assert_eq!(run(&runtime, &executable, COUNT), expected);
                }

                let stats = runtime.tuning_stats();
                assert_eq!(stats.declined(TuningDecline::NoCandidates), 1, "{stats:?}");
                assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0));
                assert_eq!(stats.omitted(), teams.len() as u64 - 1);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            },
        );
    }

    #[test]
    fn raising_the_ceiling_retries_a_key_declined_under_the_old_one() {
        const PROBE: &str = "r0604d_raise";
        const EXACT: &str = "runtime::tuning::tests::trial_workers::team::raising_the_ceiling_retries_a_key_declined_under_the_old_one";
        if !isolated(PROBE) {
            isolate(PROBE, EXACT, Some("0,1,2,3"));
            return;
        }
        deadline(30_000, || {
            let provider = ProbeProvider::new(vec![TEAM2, BASE]);
            let policy = eager().with_trial_workers(Some(1));
            let runtime = runtime_shared(provider, policy, (executor(), None));

            for _ in 0..20 {
                probe::<0>(&runtime, NUMEL);
            }

            let declined = runtime.tuning_stats();
            assert!(declined.declined(TuningDecline::NoCandidates) >= 1);
            assert_eq!(declined.sessions(), 0);

            runtime.set_trial_workers(Some(2));
            tune(&runtime, NUMEL, 200);
            assert!(runtime.tuning_stats().sessions() >= 1, "key tried again");
        });
    }

    #[test]
    fn a_measured_team_record_is_not_run_after_the_client_narrows_and_returns_on_widening() {
        const PROBE: &str = "r0606_reconfigure";
        const EXACT: &str = "runtime::tuning::tests::trial_workers::team::a_measured_team_record_is_not_run_after_the_client_narrows_and_returns_on_widening";
        if !isolated(PROBE) {
            isolate(PROBE, EXACT, Some("0,1,2,3"));
            return;
        }
        deadline(30_000, || {
            let provider = ProbeProvider::new(vec![BASE, FAST, TEAM2]);
            let widest = Arc::clone(&provider.widest);
            let runtime = runtime_shared(provider, eager(), (executor(), Some(4)));
            tune(&runtime, NUMEL, 200);

            let path = last(&probe::<0>(&runtime, NUMEL));
            assert_eq!(path.configuration().name(), "probe-team2");
            assert_eq!(path.selection(), SelectionKind::Measured);

            // The worker limit is part of the key: the narrowed client neither finds the
            // four-worker record nor runs its team, whatever it measures for itself.
            runtime
                .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(1))
                .expect("narrow");
            widest.store(0, Ordering::Release);

            for _ in 0..40 {
                let path = last(&probe::<0>(&runtime, NUMEL));
                assert_ne!(path.configuration().name(), "probe-team2");
            }

            assert!(
                widest.load(Ordering::Acquire) <= 1,
                "no team above the limit"
            );

            // The old record was kept, not trusted blindly: it serves again once the
            // limit it was measured under returns.
            runtime
                .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(4))
                .expect("widen");
            let path = last(&probe::<0>(&runtime, NUMEL));
            assert_eq!(path.configuration().name(), "probe-team2");
            assert_eq!(path.selection(), SelectionKind::Measured);
        });
    }
}
