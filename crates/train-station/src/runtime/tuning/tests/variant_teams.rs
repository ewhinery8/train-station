//! Compiled variants with a worker team: preference between classes, quarantine, guards.

#![cfg(feature = "parallel")]

use std::sync::Arc;

use super::super::record::{Candidate, Record, RecordState};
use crate::Runtime;
use crate::kernel::SelectionKind;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{Choice, Executable};
use crate::runtime::tuning::tests::subject_kit_tests_support::{
    ANY, alone, apply, compiled, gentle, product_oracle, script, tuned, unscript, until_concluded,
};

const COUNT: usize = 1 << 16;

/// The shape variants of a compiled artifact: more than one only with a worker team.
fn variants(executable: &Executable) -> usize {
    executable.report().expect("compiled").variants().len()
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
fn a_session_prefers_the_scripted_variant_and_a_hit_runs_it_with_zero_trials() {
    alone(
        "tests::variant_teams::a_session_prefers_the_scripted_variant_and_a_hit_runs_it_with_zero_trials",
        || {
            let runtime = tuned(gentle());
            let executable = compiled(&runtime);

            assert!(
                variants(&executable) >= 2,
                "a two-worker runtime compiles two classes"
            );

            let first = explain(&runtime, &executable, COUNT);
            let Choice::Variant(analytical) = first.choice() else {
                panic!("a large input is admitted by a variant");
            };
            let other = (0..variants(&executable))
                .find(|index| *index != analytical)
                .expect("another variant");

            script((other as u32, ANY, ANY), None);
            let expected = product_oracle(COUNT);
            until_concluded(&runtime, 300, || {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
            });

            let stats = runtime.tuning_stats();
            assert_eq!((stats.sessions(), stats.measured()), (1, 1), "{stats:?}");
            let hits = stats.hits();

            let tuned = explain(&runtime, &executable, COUNT);
            assert_eq!(tuned.choice(), Choice::Variant(other));
            assert_eq!(tuned.selection(), SelectionKind::Measured);
            let payback = runtime.tuning_stats().payback().expect("a measured winner");
            assert_eq!(tuned.break_even(), payback.break_even());
            assert!(
                tuned.break_even().is_some_and(|calls| calls >= 1),
                "a 600 ns saving beyond zero noise repays its trials: {payback:?}"
            );
            assert_eq!(
                runtime.tuning_stats().hits(),
                hits,
                "inspection counts no hit"
            );

            for _ in 0..6 {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
            }

            let after = runtime.tuning_stats();
            assert!(after.hits() >= hits + 6, "{after:?}");
            assert_eq!(after.measured(), 1, "the record was not retuned");
            assert_eq!(
                explain(&runtime, &executable, COUNT).choice(),
                Choice::Variant(other)
            );

            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            unscript();
        },
    );
}

#[test]
fn a_wrong_bit_variant_is_quarantined_against_the_source_reference() {
    alone(
        "tests::variant_teams::a_wrong_bit_variant_is_quarantined_against_the_source_reference",
        || {
            let runtime = tuned(gentle());
            let executable = compiled(&runtime);

            assert!(
                variants(&executable) >= 2,
                "a two-worker runtime compiles two classes"
            );

            script((1, ANY, ANY), Some((1, ANY, ANY)));
            let expected = product_oracle(COUNT);
            until_concluded(&runtime, 300, || {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
            });

            let stats = runtime.tuning_stats();
            assert!(stats.quarantined() >= 1, "{stats:?}");
            assert_eq!(stats.measured(), 0);
            unscript();
        },
    );
}

#[test]
fn a_tuned_variant_is_never_selected_when_its_guards_miss() {
    alone(
        "tests::variant_teams::a_tuned_variant_is_never_selected_when_its_guards_miss",
        || {
            let runtime = tuned(gentle());
            let executable = compiled(&runtime);

            assert!(
                variants(&executable) >= 2,
                "a two-worker runtime compiles two classes"
            );

            // Between the class floors: only the smaller team's variant admits this input.
            let floors: Vec<_> = executable
                .report()
                .expect("compiled")
                .variants()
                .iter()
                .map(crate::plan::VariantReport::floor)
                .collect();

            let (high, low) = (
                *floors.iter().max().expect("floors"),
                *floors.iter().min().expect("floors"),
            );

            assert!(high > low, "the classes have different floors");
            let count = low.max(1024);
            assert!(count < high);

            let analytical = explain(&runtime, &executable, count);
            let Choice::Variant(only) = analytical.choice() else {
                panic!("the smaller class admits");
            };

            // A record that prefers the variant whose guards miss.
            let missing = (0..variants(&executable))
                .find(|index| *index != only)
                .expect("other");

            let expected = product_oracle(count);
            assert_eq!(apply(&runtime, &executable, count), expected);

            let state = runtime.tuning();
            let (fingerprint, key) = runtime.enter(|| {
                let (x, y, z) =
                    crate::runtime::tuning::tests::subject_kit_tests_support::operands(count);
                executable
                    .variant_key(&runtime, &[&x, &y, &z])
                    .expect("a compiled subject has a key")
            });

            let record = Record::new(
                fingerprint,
                key,
                Candidate::incumbent(missing as u32, crate::kernel::KernelConfiguration::OPAQUE),
            );
            record.state.set(RecordState::Measured);
            state.store(record);

            runtime.clear_selected_paths();
            assert_eq!(apply(&runtime, &executable, count), expected);

            let stats = runtime.tuning_stats();
            assert_eq!(stats.unlisted(), 1, "{stats:?}");
            let after = explain(&runtime, &executable, count);
            assert_eq!(after.choice(), Choice::Variant(only), "the guards decide");
        },
    );
}

#[test]
fn explicit_preparation_measures_a_compiled_definition_and_publishes_only_a_record() {
    alone(
        "tests::variant_teams::explicit_preparation_measures_a_compiled_definition_and_publishes_only_a_record",
        || {
            let runtime = tuned(gentle().with_mode(super::super::TuningMode::Explicit));
            let executable = compiled(&runtime);
            let other = 1u32;
            script((other, ANY, ANY), None);
            let expected = product_oracle(COUNT);

            runtime.enter(|| {
                let (x, y, z) =
                    crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
                runtime
                    .prepare(&executable, &[&x, &y, &z])
                    .expect("prepare");
                assert_eq!(
                    bits(&x),
                    bits(
                        &crate::runtime::tuning::tests::subject_kit_tests_support::ramp(
                            COUNT, 0.25, -1.0
                        )
                    )
                );
            });
            unscript();

            let stats = runtime.tuning_stats();
            assert_eq!((stats.sessions(), stats.measured()), (1, 1), "{stats:?}");
            assert_eq!(
                explain(&runtime, &executable, COUNT).choice(),
                Choice::Variant(other as usize)
            );

            let trials = stats.trial_runs();
            assert_eq!(apply(&runtime, &executable, COUNT), expected);
            assert_eq!(runtime.tuning_stats().trial_runs(), trials);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn a_variant_timeout_stops_new_submissions_and_returns_every_block() {
    alone(
        "tests::variant_teams::a_variant_timeout_stops_new_submissions_and_returns_every_block",
        || {
            let policy = gentle()
                .with_trial_ceiling(std::time::Duration::from_nanos(4000))
                .with_session_budget(std::time::Duration::from_nanos(9000));
            let runtime = tuned(policy);
            let executable = compiled(&runtime);

            script((1, ANY, ANY), None);
            let expected = product_oracle(COUNT);

            until_concluded(&runtime, 100, || {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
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
                apply(&runtime, &executable, COUNT);
            }
            assert_eq!(runtime.tuning_stats().trial_runs(), runs);
            assert_eq!(crate::runtime::CpuExecutor::process_active(), 0);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            unscript();
        },
    );
}

#[test]
fn evicting_a_variant_record_with_a_live_executable_keeps_results_and_blocks_intact() {
    alone(
        "tests::variant_teams::evicting_a_variant_record_with_a_live_executable_keeps_results_and_blocks_intact",
        || {
            let runtime = tuned(gentle().with_record_entries(4));
            let executable = compiled(&runtime);

            script((1, ANY, ANY), None);
            let expected = product_oracle(COUNT);

            until_concluded(&runtime, 300, || {
                apply(&runtime, &executable, COUNT);
            });
            unscript();

            assert_eq!(runtime.tuning_stats().measured(), 1);

            let state = runtime.tuning();
            for index in 0..12u8 {
                let key = vec![index, 7, 7, 7, 7, 7, 7, 7, 7];
                state.store(Record::new(
                    super::super::subject::fingerprint_of(&key),
                    key.into(),
                    Candidate::SOURCE,
                ));
            }

            assert!(runtime.tuning_stats().evictions() >= 1);
            for _ in 0..3 {
                assert_eq!(apply(&runtime, &executable, COUNT), expected);
            }
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn structured_replay_rejects_a_fault_in_a_retained_output() {
    alone(
        "tests::variant_teams::structured_replay_rejects_a_fault_in_a_retained_output",
        || {
            let runtime = tuned(gentle());
            runtime.enter(|| {
                let left = crate::Tensor::ones(&[65537]).unwrap();
                let right =
                    crate::Tensor::from_iter(std::iter::repeat_n(0.5f32, 65537), &[65537]).unwrap();
                left.eval().unwrap();
                right.eval().unwrap();

                let mut builder = crate::plan::Fusion::builder(&runtime);
                let spec = |tensor: &crate::Tensor| {
                    crate::operation::TensorSpec::new(
                        tensor.dtype().identity(),
                        tensor.layout().clone(),
                        tensor.device().identity(),
                    )
                };

                let left_value = builder.input(spec(&left)).unwrap();
                let right_value = builder.input(spec(&right)).unwrap();
                let product_slot = builder
                    .operation(crate::ops::Mul, &[left_value, right_value])
                    .unwrap()[0];
                let sum_slot = builder.operation(crate::ops::Sum, &[product_slot]).unwrap()[0];
                let fusion = builder.finish(&[sum_slot, product_slot]).unwrap();
                let artifact = runtime
                    .compile(&fusion, crate::plan::CompileOptions::new())
                    .unwrap();

                assert!(!artifact.report().unwrap().variants().is_empty());

                script((1, ANY, ANY), Some((1, ANY, ANY)));
                crate::runtime::tuning::tests::trial_hooks::script_fault_output(1);
                runtime.prepare(&artifact, &[&left, &right]).unwrap();

                let stats = runtime.tuning_stats();
                assert!(stats.quarantined() > 0, "{stats:?}");

                let outputs = artifact.apply(&[&left, &right]).unwrap();
                assert_eq!(outputs[0].to_vec::<f32>().unwrap(), vec![32768.5]);
                assert_eq!(outputs[1].to_vec::<f32>().unwrap(), vec![0.5; 65537]);
                unscript();
            });
        },
    );
}
