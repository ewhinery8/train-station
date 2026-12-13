//! Residency of retained packs is part of a compiled subject's key.
//!
//! The physical variant of a matmul pair retains a packed copy of its transposed
//! operand. While the pack is resident the subject is tuned; once an eviction removes
//! it the context is cold: the call is analytical, nothing is timed against a pack the
//! next call will not repeat, and the key returns when the pack does.

use std::sync::Arc;

use super::super::TuningDecline;
use crate::kernel::SelectionKind;
use crate::operation::TensorSpec;
use crate::ops::{Add, Matmul, shared::tests::test_support::bits};
use crate::plan::{Choice, CompileOptions, Executable, Fusion};
use crate::runtime::tuning::tests::subject_kit_tests_support::{
    ANY, alone, gentle, script, tuned, unscript, until_concluded,
};
use crate::{Runtime, Tensor};

fn spec(tensor: &Tensor) -> TensorSpec {
    TensorSpec::new(
        tensor.dtype().identity(),
        tensor.layout().clone(),
        tensor.device().identity(),
    )
}

/// `left x right + left x right` over exact 65x65 operands, right transposed.
fn pair(runtime: &Runtime, left: &Tensor, right: &Tensor) -> Arc<Executable> {
    let mut builder = Fusion::builder(runtime);
    let left = builder.input(spec(left)).expect("left");
    let right = builder.input(spec(right)).expect("right");
    let product = |builder: &mut crate::plan::FusionBuilder| {
        builder
            .operation(Matmul::new(false, false), &[left, right])
            .expect("matmul")[0]
    };

    let first = product(&mut builder);
    let second = product(&mut builder);
    let output = builder.operation(Add, &[first, second]).expect("add")[0];
    let fusion = builder.finish(&[output]).expect("fusion");
    runtime
        .compile(&fusion, CompileOptions::new())
        .expect("compile")
}

fn operands() -> (Tensor, Tensor) {
    let left = Tensor::from_iter(
        (0..65 * 65).map(|i| (i % 11) as f32 * 0.125 - 0.5),
        &[65, 65],
    )
    .expect("left");
    let right = Tensor::from_iter(
        (0..65 * 65).map(|i| (i % 13) as f32 * 0.25 - 0.75),
        &[65, 65],
    )
    .expect("base")
    .transpose(0, 1)
    .expect("transpose");
    right.eval().expect("realized");

    (left, right)
}

#[test]
fn a_cold_pack_is_declined_and_the_key_returns_with_the_pack() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    alone(
        "tests::residency::a_cold_pack_is_declined_and_the_key_returns_with_the_pack",
        || {
            let runtime = tuned(gentle());

            runtime.enter(|| {
                let (left, right) = operands();
                let executable = pair(&runtime, &left, &right);
                let producer = executable
                    .report()
                    .expect("compiled")
                    .variants()
                    .first()
                    .map(crate::plan::VariantReport::producer);
                assert_eq!(producer, Some(crate::plan::Producer::PhysicalLayout));

                let report = runtime
                    .prepare_report(&executable, &[&left, &right])
                    .unwrap();
                assert_eq!(
                    report.outcome(),
                    super::super::PreparationOutcome::Declined(TuningDecline::Cold)
                );
                assert_eq!(report.trial_runs(), 0);
                assert_eq!(runtime.tuning_stats().trial_runs(), 0);
                assert_eq!(runtime.packed_cache_stats().entries, 0);
                let expected = bits(&executable.apply(&[&left, &right]).expect("first").remove(0));

                // The first application packed: the context is resident from now on.
                assert_eq!(runtime.packed_cache_stats().entries, 1);
                script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);
                until_concluded(&runtime, 300, || {
                    let out = executable.apply(&[&left, &right]).expect("apply").remove(0);
                    assert_eq!(bits(&out), expected);
                });
                unscript();

                assert_eq!(runtime.tuning_stats().measured(), 1);
                let measured = executable.explain(&[&left, &right]).expect("explain");
                assert_eq!(measured.selection(), SelectionKind::Measured);
                let report = runtime
                    .prepare_report(&executable, &[&left, &right])
                    .unwrap();
                assert_eq!(report.outcome(), super::super::PreparationOutcome::Reused);
                assert_eq!(report.trial_runs(), 0);

                // A live consumer of the earlier result survives the eviction.
                let live = executable.apply(&[&left, &right]).expect("live").remove(0);
                let declined = runtime.tuning_stats().declined(TuningDecline::Cold);
                runtime.clear_packed_cache();
                assert_eq!(runtime.packed_cache_stats().entries, 0);
                let cold = executable.explain(&[&left, &right]).expect("explain");
                assert_eq!(
                    cold.selection(),
                    SelectionKind::Analytical,
                    "a cold context reselects analytically"
                );
                assert!(matches!(cold.choice(), Choice::Variant(_)));
                let after = executable.apply(&[&left, &right]).expect("cold").remove(0);
                assert_eq!(bits(&after), expected);
                assert_eq!(bits(&live), expected, "the live consumer is intact");
                assert_eq!(
                    runtime.tuning_stats().declined(TuningDecline::Cold),
                    declined + 1,
                    "the cold call was declined, not timed"
                );

                // The cold call packed again: the resident key finds the old record.
                let again = executable.explain(&[&left, &right]).expect("explain");
                assert_eq!(again.selection(), SelectionKind::Measured);
            });

            runtime.clear_packed_cache();
            runtime.trim_memory();
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        },
    );
}

#[test]
fn a_context_without_retained_packs_is_not_applicable_and_tunes_normally() {
    alone(
        "tests::residency::a_context_without_retained_packs_is_not_applicable_and_tunes_normally",
        || {
            let runtime = tuned(gentle());
            let executable =
                crate::runtime::tuning::tests::subject_kit_tests_support::compiled(&runtime);

            script((super::super::record::SOURCE_FALLBACK, ANY, ANY), None);
            until_concluded(&runtime, 300, || {
                crate::runtime::tuning::tests::subject_kit_tests_support::apply(
                    &runtime,
                    &executable,
                    1 << 16,
                );
            });
            unscript();

            let stats = runtime.tuning_stats();
            assert_eq!(stats.declined(TuningDecline::Cold), 0);
            assert_eq!(stats.measured(), 1);
        },
    );
}
