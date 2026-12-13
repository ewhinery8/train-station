//! Session lifecycle: disabled, first use, one-shot, repeated, prepared, quarantined,
//! noisy. A fake clock and scripted schedules make every timing exact.

use super::super::{QuarantineReason, TuningMode};
use crate::Tensor;
use crate::kernel::SelectionKind;
use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, NOISY, SLOW, WRONG, eager, last, probe, runtime_with, tune,
};

const NUMEL: usize = 64;

#[test]
fn disabled_mode_is_analytical_and_touches_nothing() {
    let runtime = runtime_with(vec![BASE, FAST], eager().with_mode(TuningMode::Disabled));
    for _ in 0..40 {
        let path = last(&probe::<0>(&runtime, NUMEL));
        assert_eq!(path.selection(), SelectionKind::Disabled);
        assert_eq!(path.configuration().name(), "probe-base");
    }

    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.hits()),
        (0, 0, 0)
    );
    assert_eq!(stats.records(), 0);
    assert!(
        runtime.tuning().table_untouched(),
        "no table access when disabled"
    );

    let error = runtime
        .enter(|| {
            let input = Tensor::from_slice(&[1.0f32; NUMEL]).expect("input");
            let output = input
                .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
                .expect("apply");
            runtime.prepare(&output.executable().expect("executable"), &[&input])
        })
        .expect_err("prepare needs tuning");
    assert_eq!(error.kind(), crate::ErrorKind::Catalog);
}

#[test]
fn first_use_and_one_shot_calls_pay_no_search() {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    let first = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(first.selection(), SelectionKind::Analytical);
    assert_eq!(first.configuration().name(), "probe-base");

    // Distinct shapes, each seen once: below the reuse threshold, so nothing is kept.
    for numel in 100..160 {
        probe::<0>(&runtime, numel);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(stats.sessions(), 0);
    assert_eq!(stats.promotions(), 0);
    assert_eq!(stats.trial_runs(), 0);
    assert_eq!(stats.records(), 0, "one-shot shapes allocate no key bytes");
    assert_eq!(stats.record_bytes(), 0);
}

#[test]
fn a_repeated_shape_tunes_and_a_fresh_input_hit_does_not_retime() {
    let runtime = runtime_with(vec![BASE, FAST, SLOW, WRONG], eager());
    let calls = tune(&runtime, NUMEL, 200);
    assert!(
        calls < 60,
        "one session spreads over a few dozen calls: {calls}"
    );

    let tuned = runtime.tuning_stats();
    assert_eq!((tuned.sessions(), tuned.measured()), (1, 1));
    assert_eq!(
        tuned.quarantined(),
        1,
        "the wrong-bits schedule is quarantined"
    );
    assert!(
        tuned.trial_runs() <= 78,
        "Measure bound: {}",
        tuned.trial_runs()
    );
    assert_eq!(tuned.records(), 1);

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), "probe-fast");

    for _ in 0..20 {
        probe::<0>(&runtime, NUMEL);
    }

    let after = runtime.tuning_stats();
    assert_eq!(
        after.trial_runs(),
        tuned.trial_runs(),
        "a hit never retimes"
    );
    assert_eq!(after.hits(), tuned.hits() + 21);
    assert_eq!(after.sessions(), 1);

    let payback = after.payback().expect("a measured winner has a payback");
    assert_eq!(payback.saving_nanos(), 600);
    assert_eq!(payback.extra_cost_nanos(), after.trial_nanos());
    let break_even = payback.break_even().expect("the saving exceeds the noise");
    assert_eq!(break_even, after.trial_nanos().div_ceil(600));
    assert_eq!(
        payback.net_nanos(1000),
        600 * 1000 - after.trial_nanos() as i128
    );
    assert!(
        payback.net_nanos(1) < 0,
        "one call does not repay the search"
    );
}

#[test]
fn explicit_prepare_publishes_only_a_record() {
    let runtime = runtime_with(vec![BASE, FAST], eager().with_mode(TuningMode::Explicit));

    for _ in 0..30 {
        probe::<0>(&runtime, NUMEL);
    }
    assert_eq!(
        runtime.tuning_stats().sessions(),
        0,
        "explicit mode never searches"
    );

    runtime.enter(|| {
        let data: Vec<f32> = (0..NUMEL).map(|index| index as f32).collect();
        let input = Tensor::from_slice(&data).expect("input");
        let deferred = input
            .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
            .expect("apply");
        let executable = deferred.executable().expect("executable");
        runtime.prepare(&executable, &[&input]).expect("prepare");
        assert_eq!(
            input.to_vec::<f32>().expect("input"),
            data,
            "inputs are untouched"
        );
    });

    let prepared = runtime.tuning_stats();
    assert_eq!(
        (prepared.sessions(), prepared.measured(), prepared.records()),
        (1, 1, 1)
    );

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), "probe-fast");
    assert_eq!(runtime.tuning_stats().trial_runs(), prepared.trial_runs());

    // Preparing again finds the record and runs nothing.
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; NUMEL]).expect("input");
        let deferred = input
            .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
            .expect("apply");
        let executable = deferred.executable().expect("executable");
        runtime
            .prepare(&executable, &[&input])
            .expect("prepare again");
    });
    assert_eq!(runtime.tuning_stats().trial_runs(), prepared.trial_runs());
}

#[test]
fn a_wrong_result_is_quarantined_with_one_diagnostic() {
    let runtime = runtime_with(vec![BASE, WRONG, FAST], eager());
    tune(&runtime, NUMEL, 200);
    let stats = runtime.tuning_stats();
    assert_eq!(stats.quarantined(), 1);
    let diagnostics = runtime.tuning_diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(diagnostics[0].reason(), QuarantineReason::WrongBits);
    assert_eq!(diagnostics[0].configuration().name(), "probe-wrong");
    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(
        path.configuration().name(),
        "probe-fast",
        "the faster wrong schedule never wins"
    );
}

#[test]
fn noise_beyond_the_gain_keeps_the_incumbent() {
    let runtime = runtime_with(vec![BASE, NOISY], eager());
    tune(&runtime, NUMEL, 200);
    let stats = runtime.tuning_stats();
    assert_eq!((stats.measured(), stats.inconclusive()), (0, 1));

    for _ in 0..3 {
        let path = last(&probe::<0>(&runtime, NUMEL));
        assert_eq!(path.selection(), SelectionKind::Inconclusive);
        assert_eq!(path.configuration().name(), "probe-base");
    }

    assert!(stats.payback().is_none());
}

#[test]
fn clearing_tuning_records_resets_residency_and_keeps_counters_and_sessions() {
    let runtime = runtime_with(vec![BASE, FAST, SLOW], eager());
    tune(&runtime, NUMEL, 200);
    let tuned = runtime.tuning_stats();
    assert_eq!((tuned.records(), tuned.measured()), (1, 1));
    assert!(tuned.record_bytes() > 0);

    let fork = runtime.fork();
    runtime.clear_tuning_records();
    let cleared = runtime.tuning_stats();
    assert_eq!((cleared.records(), cleared.record_bytes()), (0, 0));
    assert_eq!(
        cleared.sessions(),
        tuned.sessions(),
        "counters stay cumulative"
    );
    assert_eq!(cleared.measured(), tuned.measured());
    assert_eq!(fork.tuning_stats().records(), 0);

    // The cleared shape is analytical again, then tunes once more and records anew.
    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Analytical);
    tune(&runtime, NUMEL, 200);
    let again = runtime.tuning_stats();
    assert_eq!(
        (again.sessions(), again.measured(), again.records()),
        (2, 2, 1)
    );
    assert_eq!(again.record_bytes(), tuned.record_bytes());

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), "probe-fast");

    // Clearing an empty table is a no-op.
    runtime.clear_tuning_records();
    runtime.clear_tuning_records();
    assert_eq!(runtime.tuning_stats().records(), 0);
}

#[test]
fn clearing_tuning_records_leaves_a_running_session_to_finish_and_store() {
    let runtime = runtime_with(vec![BASE, FAST, SLOW], eager());
    let mut calls = 0;

    while !runtime.tuning().session_live() {
        probe::<0>(&runtime, NUMEL);
        calls += 1;
        assert!(calls < 200, "a repeated shape starts a session");
    }

    runtime.clear_tuning_records();
    assert!(
        runtime.tuning().session_live(),
        "the session is undisturbed"
    );
    tune(&runtime, NUMEL, 200);
    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.measured(), stats.records()),
        (1, 1, 1)
    );

    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), "probe-fast");
}

#[test]
fn clearing_tuning_records_does_nothing_when_tuning_is_disabled() {
    let runtime = runtime_with(vec![BASE, FAST], eager().with_mode(TuningMode::Disabled));
    probe::<0>(&runtime, NUMEL);
    runtime.clear_tuning_records();
    assert!(runtime.tuning().table_untouched());
    let stats = runtime.tuning_stats();
    assert_eq!((stats.records(), stats.sessions()), (0, 0));
    let path = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Disabled);
}
