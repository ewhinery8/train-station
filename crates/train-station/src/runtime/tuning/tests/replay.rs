//! Replay eligibility filters alternatives without weakening the incumbent's guards.

use std::cell::Cell;

use crate::SelectionKind;
use crate::runtime::tuning::record::Candidate;
use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, SLOW, Spec, eager, last, probe, runtime_with, tune,
};
use crate::runtime::tuning::tests::trial_hooks;
use crate::runtime::tuning::{ImportOutcome, TuningDecline, TuningMode};

const NUMEL: usize = 64;
const EXCLUDED: Spec = Spec {
    replay: false,
    ..SLOW
};

thread_local! {
    static PRIVATE_RUNS: Cell<[u64; 3]> = const { Cell::new([0; 3]) };
}

fn count_private_runs(candidate: &Candidate) -> u64 {
    let index = match candidate.configuration.identity().name() {
        "probe-base" => 0,
        "probe-fast" => 1,
        "probe-slow" => 2,
        name => panic!("unexpected private schedule: {name}"),
    };
    let mut runs = PRIVATE_RUNS.get();
    runs[index] += 1;
    PRIVATE_RUNS.set(runs);
    0
}

#[test]
fn unsafe_alternative_does_not_suppress_replayable_pair() {
    let control = runtime_with(vec![BASE, FAST], eager());
    tune(&control, NUMEL, 200);
    assert_eq!(control.tuning_stats().measured(), 1);

    PRIVATE_RUNS.set([0; 3]);
    trial_hooks::script_cost(count_private_runs);
    let runtime = runtime_with(vec![BASE, FAST, EXCLUDED], eager());
    tune(&runtime, NUMEL, 200);

    let stats = runtime.tuning_stats();
    let runs = PRIVATE_RUNS.get();

    assert!(
        runs[0] > 0 && runs[1] > 0,
        "both safe schedules replay: {runs:?}"
    );
    assert_eq!(runs[2], 0, "the excluded schedule never replays");
    assert_eq!(stats.trial_runs(), runs.iter().sum::<u64>());
    assert_eq!(stats.trial_runs(), control.tuning_stats().trial_runs());
    assert_eq!(
        (stats.sessions(), stats.measured(), stats.records()),
        (1, 1, 1)
    );
    assert_eq!(stats.omitted(), 1);
    assert_eq!(stats.declined(TuningDecline::NotReplayable), 0);
    assert!(stats.validated() > 0, "safe outputs were compared");

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), FAST.name);

    for script in [vec![BASE, FAST], vec![BASE, FAST, EXCLUDED]] {
        let disabled = runtime_with(script, eager().with_mode(TuningMode::Disabled));
        for _ in 0..40 {
            let path = last(&probe::<0>(&disabled, NUMEL));
            assert_eq!(path.selection(), SelectionKind::Disabled);
            assert_eq!(path.configuration().name(), BASE.name);
        }
        assert!(disabled.tuning().table_untouched());
        assert_eq!(disabled.tuning_stats().trial_runs(), 0);
    }

    assert_eq!(
        PRIVATE_RUNS.get(),
        runs,
        "ordinary dispatch ran no private work"
    );

    trial_hooks::clear();
}

#[test]
fn excluding_every_alternative_keeps_the_incumbent_without_trials() {
    let runtime = runtime_with(vec![BASE, EXCLUDED], eager());
    for _ in 0..40 {
        let path = last(&probe::<0>(&runtime, NUMEL));
        assert_eq!(path.selection(), SelectionKind::Analytical);
        assert_eq!(path.configuration().name(), BASE.name);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.records(), stats.trial_runs(), stats.sessions()),
        (1, 0, 0)
    );
    assert_eq!(stats.declined(TuningDecline::NoCandidates), 1);
    assert_eq!(stats.declined(TuningDecline::NotReplayable), 0);
    assert_eq!(stats.omitted(), 1);
}

#[test]
fn unsafe_alternative_does_not_suppress_imported_replayable_winner() {
    let source = runtime_with(vec![BASE, FAST], eager());
    tune(&source, NUMEL, 200);
    assert_eq!(source.tuning_stats().measured(), 1);

    let runtime = runtime_with(vec![BASE, FAST, EXCLUDED], eager());
    let report = runtime.import_tuning(&source.export_tuning());
    assert_eq!(report.outcome(), ImportOutcome::Accepted);
    assert_eq!(report.accepted(), 1);

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), FAST.name);
    let stats = runtime.tuning_stats();
    assert_eq!(
        (
            stats.import_ineligible(),
            stats.sessions(),
            stats.trial_runs()
        ),
        (0, 0, 0)
    );
}

#[test]
fn an_imported_non_replayable_winner_is_rejected_before_execution() {
    let source = runtime_with(vec![BASE, FAST], eager());
    tune(&source, NUMEL, 200);
    assert_eq!(source.tuning_stats().measured(), 1);
    assert_eq!(
        last(&probe::<0>(&source, NUMEL)).configuration().name(),
        FAST.name
    );

    // Replay permission is absent from the wire parameters. Adoption must consult
    // the current proposals even when the schedule's stored identity still matches.
    let excluded_winner = Spec {
        replay: false,
        ..FAST
    };
    let runtime = runtime_with(vec![BASE, excluded_winner, SLOW], eager());
    let report = runtime.import_tuning(&source.export_tuning());
    assert_eq!(report.outcome(), ImportOutcome::Accepted);
    assert_eq!(report.accepted(), 1);

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Analytical);
    assert_eq!(path.configuration().name(), BASE.name);
    let stats = runtime.tuning_stats();
    assert_eq!(stats.import_ineligible(), 1);
    assert_eq!(
        (stats.records(), stats.sessions(), stats.trial_runs()),
        (0, 0, 0)
    );
}
