//! Compiled variants as tuning subjects: preference, source fallback, guards, residency.

use std::sync::Arc;

use crate::kernel::SelectionKind;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{Choice, Executable};
use crate::runtime::tuning::tests::subject_kit_tests_support::{
    ANY, alone, apply, compiled, gentle, product_oracle, script, tuned, unscript, until_concluded,
};
use crate::{Runtime, Tensor};

const COUNT: usize = 1 << 16;

#[test]
fn explicit_compiled_preparation_reports_the_selected_source_and_guard_miss() {
    use super::super::{PreparationOutcome, TuningDecline, TuningMode};
    use crate::runtime::tuning::tests::subject_kit_tests_support::operands;

    alone(
        "tests::variants::explicit_compiled_preparation_reports_the_selected_source_and_guard_miss",
        || {
            let runtime = tuned(gentle().with_mode(TuningMode::Explicit));
            let executable = compiled(&runtime);
            script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);

            runtime.enter(|| {
                let (x, y, z) = operands(COUNT);
                let inputs = [&x, &y, &z];
                let before = runtime.tuning_stats().trial_runs();
                let report = runtime.prepare_report(&executable, &inputs).unwrap();
                assert_eq!(report.outcome(), PreparationOutcome::Measured);
                assert!(report.trial_runs() > 1);
                let measured_runs = report.trial_runs();
                assert_eq!(
                    report.trial_runs(),
                    runtime.tuning_stats().trial_runs() - before
                );
                let retained = runtime.prepare_report(&executable, &inputs).unwrap();
                assert_eq!(retained.outcome(), PreparationOutcome::Reused);
                assert_eq!(retained.trial_runs(), 0);
                let explained = executable.explain(&inputs).unwrap();
                assert_eq!(explained.selection(), SelectionKind::Measured);
                assert_eq!(explained.choice(), Choice::Fallback);
                assert_eq!(apply(&runtime, &executable, COUNT), product_oracle(COUNT));

                let tracked = x.requires_grad(true).unwrap();
                let report = runtime
                    .prepare_report(&executable, &[&tracked, &y, &z])
                    .unwrap();
                assert_eq!(
                    report.outcome(),
                    PreparationOutcome::Declined(TuningDecline::TrackedInputs)
                );
                assert_eq!(report.trial_runs(), 0);
                assert!(tracked.grad().is_none());

                let (empty_x, empty_y, empty_z) = operands(0);
                let empty = [&empty_x, &empty_y, &empty_z];
                let report = runtime.prepare_report(&executable, &empty).unwrap();
                assert_eq!(
                    report.outcome(),
                    PreparationOutcome::Declined(TuningDecline::NoCandidates)
                );
                assert_eq!(report.trial_runs(), 0);
                let explained = executable.explain(&empty).unwrap();
                assert_eq!(explained.choice(), Choice::Fallback);
                assert_ne!(explained.selection(), SelectionKind::Measured);
                assert!(apply(&runtime, &executable, 0).is_empty());
                assert_eq!(runtime.tuning_stats().trial_runs(), before + measured_runs);
                assert!(runtime.tuning().preparation.get().is_none());
            });
            unscript();
        },
    );
}

fn explain(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    count: usize,
) -> crate::plan::Explanation {
    runtime.enter(|| {
        let (x, y, z) = crate::runtime::tuning::tests::subject_kit_tests_support::operands(count);
        executable.explain(&[&x, &y, &z]).expect("explain")
    })
}

#[test]
fn the_complete_source_can_win_and_is_reported_as_a_measured_fallback() {
    alone(
        "tests::variants::the_complete_source_can_win_and_is_reported_as_a_measured_fallback",
        || {
            let runtime = tuned(gentle());
            let executable = compiled(&runtime);
            script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);
            let expected = product_oracle(COUNT);

            until_concluded(&runtime, 300, || {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
            });

            let stats = runtime.tuning_stats();
            assert_eq!(stats.measured(), 1, "{stats:?}");
            let explained = explain(&runtime, &executable, COUNT);
            assert_eq!(explained.choice(), Choice::Fallback);
            assert_eq!(explained.miss(), None, "a preference is not a guard miss");
            assert_eq!(explained.selection(), SelectionKind::Measured);

            runtime.clear_selected_paths();
            assert_eq!(apply(&runtime, &executable, COUNT), expected);
            let path = runtime
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "compiled_apply")
                .expect("the source path is recorded");
            assert_eq!(path.selection(), SelectionKind::Measured);
            unscript();
        },
    );
}

#[test]
fn compiled_reference_quarantines_wrong_lowering() {
    use std::sync::atomic::Ordering;

    use crate::no_grad;
    use crate::runtime::{
        QuarantineReason, TuningMode, tuning::tests::reference_tests_support::fixture,
        tuning::tests::subject_kit_tests_support::take_records,
    };

    alone(
        "tests::variants::compiled_reference_quarantines_wrong_lowering",
        || {
            for mode in [TuningMode::Automatic, TuningMode::Explicit] {
                let (runtime, counts, executable) = fixture(gentle().with_mode(mode));
                script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);

                runtime.enter(|| {
                    let input = Tensor::from_slice(&[-2.0f32, -1.0, 0.5, 3.0])
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();
                    runtime.prepare(&executable, &[&input]).unwrap();
                    assert_eq!(
                        runtime.tuning_stats().sessions(),
                        0,
                        "tracked inputs decline"
                    );
                    assert!(
                        counts
                            .runs
                            .iter()
                            .all(|count| count.load(Ordering::Relaxed) == 0)
                    );

                    let guard = no_grad();
                    let apply = || {
                        let outputs = executable.apply(&[&input]).unwrap();
                        assert_eq!(outputs.len(), 1);
                        assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [4.0, 1.0, 0.25, 9.0]);
                        assert_eq!(outputs[0].dtype().identity(), input.dtype().identity());
                        assert_eq!(outputs[0].device().identity(), input.device().identity());
                        assert_eq!(outputs[0].layout(), input.layout());
                        assert!(outputs[0].track().is_none());
                        assert!(outputs[0].grad().is_none() && input.grad().is_none());
                    };

                    if mode == TuningMode::Explicit {
                        runtime.prepare(&executable, &[&input]).unwrap();
                        assert_eq!(counts.runs[0].load(Ordering::Relaxed), 1);
                        // A rejected first candidate need not run the incumbent.
                        // Exercise its production output before checking all callbacks.
                        apply();
                    } else {
                        until_concluded(&runtime, 100, apply);
                    }

                    let stats = runtime.tuning_stats();
                    assert_eq!(stats.sessions(), 1, "{stats:?}");
                    assert_eq!(stats.quarantined(), 1, "{stats:?}");
                    assert_eq!(stats.measured(), 0, "wrong ordinary candidate cannot win");
                    assert!(
                        counts
                            .runs
                            .iter()
                            .all(|count| count.load(Ordering::Relaxed) > 0)
                    );
                    assert_eq!(
                        runtime.tuning_diagnostics()[0].reason(),
                        QuarantineReason::WrongBits
                    );

                    assert_eq!(
                        executable.explain(&[&input]).unwrap().choice(),
                        Choice::Variant(0)
                    );
                    let wrong_runs = counts.runs[2].load(Ordering::Relaxed);
                    for _ in 0..3 {
                        apply();
                    }
                    assert_eq!(counts.runs[2].load(Ordering::Relaxed), wrong_runs);
                    assert_eq!(input.to_vec::<f32>().unwrap(), [-2.0, -1.0, 0.5, 3.0]);
                    let records = take_records(runtime.tuning());
                    assert_eq!(records.len(), 1);
                    assert_eq!(records[0].quarantine, 1 << 1);
                    drop(guard);
                    assert!(crate::gradtrack::is_highball());
                    assert!(input.grad().is_none());
                });

                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
                unscript();
            }
        },
    );
}

#[test]
fn an_epoch_bump_leaves_a_measured_record_unused_and_the_call_on_the_source() {
    alone(
        "tests::variants::an_epoch_bump_leaves_a_measured_record_unused_and_the_call_on_the_source",
        || {
            let runtime = tuned(gentle());
            let executable = compiled(&runtime);
            script((ANY, ANY, ANY), None);
            let expected = product_oracle(COUNT);
            until_concluded(&runtime, 300, || {
                apply(&runtime, &executable, COUNT);
            });
            unscript();

            runtime.cpu_executor().refresh_topology().expect("refresh");
            let explained = explain(&runtime, &executable, COUNT);
            assert_eq!(explained.choice(), Choice::Fallback);
            assert_eq!(explained.miss(), Some(crate::plan::MissReason::Stale));
            assert_eq!(apply(&runtime, &executable, COUNT), expected);
        },
    );
}

#[test]
fn a_training_application_tunes_only_numeric_replay_before_publishing_gradients() {
    let runtime = tuned(gentle());
    let executable = compiled(&runtime);

    runtime.enter(|| {
        for invocation in 0..20 {
            let (x, y, _) =
                crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
            let z = crate::runtime::tuning::tests::subject_kit_tests_support::ramp(
                COUNT,
                0.125,
                invocation as f32,
            );
            let x: Tensor = x.requires_grad(true).expect("leaf");
            let outputs = executable.apply(&[&x, &y, &z]).expect("apply");
            outputs[0].retain_grad().expect("retain");
            outputs[0].eval().expect("eval");
            assert!(x.grad().is_none());
            assert!(outputs[0].grad().is_none());
            let factor = z.to_vec::<f32>().expect("factor");
            for (retain, count) in [(true, 1.0), (false, 2.0)] {
                outputs[0]
                    .backward_with(crate::BackwardOptions {
                        seed: Some(Tensor::ones(&[COUNT]).expect("seed")),
                        retain,
                    })
                    .expect("backward");
                let expected: Vec<_> = factor
                    .iter()
                    .map(|value| (count * value).to_bits())
                    .collect();
                assert_eq!(bits(&x.grad().expect("gradient")), expected);
                assert_eq!(
                    outputs[0]
                        .grad()
                        .expect("retained")
                        .to_vec::<f32>()
                        .expect("seed"),
                    vec![count; COUNT]
                );
            }
        }
    });

    let stats = runtime.tuning_stats();
    assert!(stats.sessions() > 0 && stats.trial_runs() > 0, "{stats:?}");
    let records =
        crate::runtime::tuning::tests::subject_kit_tests_support::take_records(runtime.tuning());
    assert_eq!(records.len(), stats.records() as usize);
}

#[test]
fn a_disabled_runtime_leaves_compiled_application_exactly_as_it_was() {
    let policy = super::super::TuningPolicy::new().with_mode(super::super::TuningMode::Disabled);
    let runtime = tuned(policy);
    let executable = compiled(&runtime);
    let expected = product_oracle(COUNT);

    for _ in 0..20 {
        assert_eq!(apply(&runtime, &executable, COUNT), expected);
    }

    let explained = explain(&runtime, &executable, COUNT);
    assert_eq!(explained.selection(), SelectionKind::Disabled);
    assert_eq!(explained.break_even(), None);
    assert!(matches!(explained.choice(), Choice::Variant(_)));
    let stats = runtime.tuning_stats();
    assert_eq!(
        (
            stats.sessions(),
            stats.hits(),
            stats.records(),
            stats.trial_runs()
        ),
        (0, 0, 0, 0)
    );
    assert!(
        runtime.tuning().table_untouched(),
        "the table was never bound"
    );
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
}
