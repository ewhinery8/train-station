//! Oracle scoring tests for the norm, moment, log-sum-exp and scan formulas.

use crate::correctness::oracle::score::{score_forward, score_vjp};
use crate::correctness::oracle::types::OracleStatus;

#[test]
fn empty_softmax_oracles_skip_unaddressed_rows_and_zero_the_original_storage_leaf() {
    use crate::correctness::oracle::{
        WideOperand, evaluate_forward, evaluate_vjp, forward_targets_with, vjp_targets_with,
    };
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    for shape in [
        vec![1usize << 30, 1usize << 30, 0],
        vec![1usize << 32, 1usize << 32, 0],
    ] {
        let attributes = (-1i64).to_le_bytes();

        for family in ["softmax", "log_softmax"] {
            let forward =
                evaluate_forward(family, &[vec![]], std::slice::from_ref(&shape), &attributes)
                    .unwrap();
            assert!(forward.values.is_empty());
            let gradients = evaluate_vjp(
                family,
                &[vec![]],
                std::slice::from_ref(&shape),
                &[],
                &attributes,
            )
            .unwrap();
            assert_eq!(gradients, [Vec::<f64>::new()]);

            let operands = [WideOperand {
                shape: shape.clone(),
                values: vec![],
                wide: true,
            }];
            let typed_family = format!("{family}_f64");
            assert!(
                forward_targets_with(&typed_family, &operands, &attributes)
                    .unwrap()
                    .targets
                    .is_empty()
            );
            let targets = vjp_targets_with(&typed_family, &operands, &[], &attributes).unwrap();
            assert!(targets[0].targets.is_empty());

            for brain in [false, true] {
                let fixture = Fixture::new(
                    vec![StorageBase::typed(
                        "input",
                        if brain { "bf16" } else { "f16" },
                        (
                            vec![],
                            crate::correctness::dtype_half::encode(1.0, brain)
                                .to_le_bytes()
                                .to_vec(),
                        ),
                    )],
                    vec![FixtureTensor::new(
                        "input",
                        TensorLayout {
                            shape: shape.clone(),
                            byte_strides: vec![0; shape.len()],
                            byte_offset: 0,
                        },
                        TensorIdentity {
                            base_id: "input".into(),
                            leaf_id: Some("input".into()),
                            view_recipe: ViewRecipe::Expand {
                                shape: shape.clone(),
                            },
                        },
                    )],
                );

                let (output, gradients, seed) =
                    super::typed_softmax::expected(&fixture, (-1, family == "log_softmax"), brain);

                assert_eq!(
                    output.shape(),
                    shape
                        .iter()
                        .map(|&extent| extent as u64)
                        .collect::<Vec<_>>()
                );
                assert!(output.bytes().is_empty() && seed.is_empty());
                assert!(gradients[0].shape().is_empty());
                assert_eq!(gradients[0].bytes(), &[0, 0]);
            }
        }
    }
}

#[test]
fn large_offset_log_softmax_rejects_a_rounded_normalizer() {
    let inputs = vec![vec![1.0e8f32, 1.0e8]];
    let shapes = vec![vec![2usize]];
    let attributes = 0i64.to_le_bytes();
    let truth = -(2.0f32.ln());

    let good = score_forward(
        "log_softmax",
        &inputs,
        &shapes,
        &attributes,
        &[truth, truth],
        None,
    );
    assert_eq!(good.status(), OracleStatus::Pass);

    let fault = score_forward(
        "log_softmax",
        &inputs,
        &shapes,
        &attributes,
        &[0.0, 0.0],
        None,
    );
    assert_eq!(fault.status(), OracleStatus::Fail);
}

#[test]
fn large_offset_logsumexp_gradient_uses_the_published_output() {
    let inputs = vec![vec![1.0e8f32, 1.0e8]];
    let shapes = vec![vec![2usize]];
    let attributes = train_station::ops::AxisKeep::new(0, false).encode();

    let precise = score_vjp(
        "logsumexp",
        &inputs,
        &shapes,
        &attributes,
        &[1.0],
        &[Some(vec![1.0, 1.0])],
        &[true],
    );
    assert_eq!(precise.status(), OracleStatus::Pass);

    let rounded = score_vjp(
        "logsumexp",
        &inputs,
        &shapes,
        &attributes,
        &[1.0],
        &[Some(vec![0.5, 0.5])],
        &[true],
    );
    assert_eq!(rounded.status(), OracleStatus::Fail);
}

fn norm_attributes(order: f32) -> Vec<u8> {
    train_station::NormOptions::new(order, Some(Box::new([0])), false).encode()
}

/// Lane, order, seed, LibTorch gradient, and the all-NaN gradient the oracle must reject.
type NonfiniteCase<'a> = (&'a [f32], f32, f32, [f32; 2], [f32; 2]);

fn norm_vjp_status(lane: &[f32], order: f32, seed: f32, candidate: &[f32]) -> OracleStatus {
    score_vjp(
        "norm",
        &[lane.to_vec()],
        &[vec![lane.len()]],
        &norm_attributes(order),
        &[seed],
        &[Some(candidate.to_vec())],
        &[true],
    )
    .status()
}

/// A gradient that is NaN in every lane whenever the norm is not finite, or `[0, 0]` for a zero
/// vector with an infinite seed, differs from LibTorch and must fail.
#[test]
fn norm_gradient_oracle_scores_libtorch_at_nonfinite_norms_and_rejects_all_nan() {
    let inf = f32::INFINITY;
    let nan = f32::NAN;
    let overflow = [1.0e30f32, 1.0e30];
    let cases: [NonfiniteCase; 5] = [
        (&[1.0, inf], inf, 1.0, [0.0, 1.0], [nan, nan]),
        (&[1.0, inf], 2.0, 1.0, [0.0, nan], [nan, nan]),
        (&[1.0, nan], inf, 1.0, [0.0, 0.0], [nan, nan]),
        (&overflow, 2.0, 1.0, [0.0, 0.0], [nan, nan]),
        (&[0.0, 0.0], 2.0, inf, [nan, nan], [0.0, 0.0]),
    ];

    for (lane, order, seed, libtorch, rejected) in cases {
        let name = format!("{lane:?} p={order} seed={seed}");
        assert_eq!(
            norm_vjp_status(lane, order, seed, &libtorch),
            OracleStatus::Pass,
            "{name}"
        );
        assert_eq!(
            norm_vjp_status(lane, order, seed, &rejected),
            OracleStatus::Fail,
            "{name}"
        );
    }
}

#[test]
fn norm_gradient_oracle_keeps_finite_orders_and_p_zero_at_zero() {
    let lane = [1.0f32, -2.0, 0.0, 3.0];
    let total = (1.0f64 + 8.0 + 27.0).powf(1.0 / 3.0);

    let cube: Vec<f32> = lane
        .iter()
        .map(|x| (2.5 * f64::from(*x) * f64::from(x.abs()) / (total * total)) as f32)
        .collect();

    assert_eq!(norm_vjp_status(&lane, 3.0, 2.5, &cube), OracleStatus::Pass);
    assert_eq!(
        norm_vjp_status(&lane, 0.0, 2.5, &[0.0; 4]),
        OracleStatus::Pass
    );
    assert_eq!(
        norm_vjp_status(&lane, 0.0, 2.5, &[0.0, 0.0, f32::NAN, 0.0]),
        OracleStatus::Fail
    );
    assert_eq!(
        norm_vjp_status(&[1.0, -1.0, 0.5], f32::INFINITY, 3.0, &[1.5, -1.5, 0.0]),
        OracleStatus::Pass
    );
}

#[test]
fn zero_order_norm_counts_nonfinite_values_and_rejects_nan_propagation() {
    // ATen NormZeroOps counts data != 0 before any NaN propagation.
    let lane = [0.0, -0.0, f32::NAN, f32::INFINITY, 1.0];
    for (candidate, expected) in [(3.0, OracleStatus::Pass), (f32::NAN, OracleStatus::Fail)] {
        let result = score_forward(
            "norm",
            &[lane.to_vec()],
            &[vec![lane.len()]],
            &norm_attributes(0.0),
            &[candidate],
            None,
        );
        assert_eq!(result.status(), expected);
    }

    assert_eq!(
        norm_vjp_status(&lane, 0.0, f32::NAN, &[0.0; 5]),
        OracleStatus::Pass
    );
}

#[test]
fn masked_rows_with_a_negative_infinity_block_score_against_the_finite_oracle() {
    let mut lane = vec![f32::NEG_INFINITY; 3072];
    lane[1030] = 2.0;
    lane[2500] = 1.0;
    let shapes = vec![vec![lane.len()]];
    let truth = 2.0 + (1.0f64 + (-1.0f64).exp()).ln();
    let attributes = train_station::ops::AxisKeep::new(0, false).encode();

    let good = score_forward(
        "logsumexp",
        std::slice::from_ref(&lane),
        &shapes,
        &attributes,
        &[truth as f32],
        None,
    );
    assert_eq!(good.status(), OracleStatus::Pass);

    let nan = score_forward(
        "logsumexp",
        std::slice::from_ref(&lane),
        &shapes,
        &attributes,
        &[f32::NAN],
        None,
    );
    assert_eq!(nan.status(), OracleStatus::Fail);
}

/// LibTorch 2.14 returns NaN for every entry of a log_softmax row that holds `+Inf` (the
/// normalizer is NaN); the oracle says so, and a candidate that returns the mathematical limit
/// `[-Inf, NaN, -Inf]` is rejected.
#[test]
fn log_softmax_of_a_row_with_positive_infinity_is_nan_throughout() {
    let inputs = vec![vec![1.0f32, f32::INFINITY, 2.0]];
    let shapes = vec![vec![3usize]];
    let attributes = 0i64.to_le_bytes();
    let all_nan = [f32::NAN; 3];
    let good = score_forward("log_softmax", &inputs, &shapes, &attributes, &all_nan, None);
    assert_eq!(good.status(), OracleStatus::Pass);
    let limit = [f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY];
    let fault = score_forward("log_softmax", &inputs, &shapes, &attributes, &limit, None);
    assert_eq!(fault.status(), OracleStatus::Fail);
}
