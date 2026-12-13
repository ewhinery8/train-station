//! Tiled and compiled-variant records through export and import. Both need a worker
//! team to have a second schedule to prefer.

#![cfg(feature = "parallel")]

use crate::kernel::SelectionKind;
use crate::plan::Choice;
use crate::runtime::tuning::tests::subject_kit_tests_support::{
    ANY, alone, apply, compiled, fused, gentle, oracle, product_oracle, run, script, tuned,
    unscript, until_concluded,
};

const COUNT: usize = 1 << 16;

#[test]
fn a_tiled_record_selects_the_same_schedule_in_a_fresh_runtime_with_no_trials() {
    alone(
        "tests::transfer_subjects::a_tiled_record_selects_the_same_schedule_in_a_fresh_runtime_with_no_trials",
        || {
            let source = tuned(gentle());
            let executable = fused(&source, COUNT);
            let list = executable.plan().tiled_configurations();
            let other = list
                .iter()
                .find(|entry| entry.parameters() != executable.plan().configuration().parameters())
                .expect("the plan list offers a second schedule");

            script((ANY, other.workers(), u32::from(other.tile_n())), None);
            until_concluded(&source, 300, || {
                run(&source, &executable, COUNT);
            });
            unscript();

            assert_eq!(source.tuning_stats().measured(), 1);
            let blob = source.export_tuning();

            let fresh = tuned(gentle());
            let again = fused(&fresh, COUNT);
            assert_eq!(fresh.import_tuning(&blob).accepted(), 1);
            fresh.clear_selected_paths();
            assert_eq!(run(&fresh, &again, COUNT), oracle(COUNT));

            let path = fresh
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "interpreted_tile")
                .expect("tiled path");
            assert_eq!(path.selection(), SelectionKind::Measured);
            assert_eq!(
                (path.workers(), u32::from(path.tile_n())),
                (other.workers(), u32::from(other.tile_n()))
            );

            let stats = fresh.tuning_stats();
            assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0), "{stats:?}");
        },
    );
}

#[test]
fn a_variant_record_selects_the_same_variant_in_a_fresh_runtime_with_no_trials() {
    alone(
        "tests::transfer_subjects::a_variant_record_selects_the_same_variant_in_a_fresh_runtime_with_no_trials",
        || {
            let source = tuned(gentle());
            let executable = compiled(&source);
            assert!(executable.report().expect("compiled").variants().len() >= 2);

            script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);
            until_concluded(&source, 300, || {
                apply(&source, &executable, COUNT);
            });
            unscript();
            let blob = source.export_tuning();

            // The nested tiled schedule of a variant is its own subject: keep it from starting
            // a session here so the counters below speak only about the variant record.
            let fresh = tuned(gentle().with_minimum_reuse(200));
            let again = compiled(&fresh);
            assert_eq!(fresh.import_tuning(&blob).accepted(), 1);
            assert_eq!(apply(&fresh, &again, COUNT), product_oracle(COUNT));

            let explained = fresh.enter(|| {
                let (x, y, z) =
                    crate::runtime::tuning::tests::subject_kit_tests_support::operands(COUNT);
                again.explain(&[&x, &y, &z]).expect("explain")
            });
            assert_eq!(explained.choice(), Choice::Fallback);
            assert_eq!(explained.selection(), SelectionKind::Measured);

            let stats = fresh.tuning_stats();
            assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0), "{stats:?}");
        },
    );
}
