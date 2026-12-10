//! Independent seeded Jacobians, mask classes, empty boundaries and logical leaves.

pub(super) mod bits_adjoint;
pub(super) mod bits_adjoint_reference;
pub(super) mod bits_cases;
pub(super) mod bits_contract;
pub(super) mod bits_contract_causal;
pub(super) mod bits_forward;
pub(super) mod bits_grouped;
pub(super) mod bits_operands;
pub(super) mod bits_reference;
pub(super) mod configuration;
pub(super) mod dtyped_configuration;
pub(super) mod dtyped_tests;
pub(super) mod grouped_dropout;
pub(super) mod options_tests;
pub(super) mod selection;
pub(super) mod value_product_tests;

use super::AttentionOptions;
use crate::{BackwardOptions, Tensor};

pub(super) fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

#[test]
fn small_attention_signed_seeded_vjp_and_retained_mask_match_independent_jacobian() {
    let qv = [0.25f32, -0.5, 1.0, 0.75];
    let kv = [0.5f32, -1.0, 0.0, 0.25, 1.5, 0.5];
    let vv = [1.0f32, -2.0, 0.5, 3.0, -1.0, 0.25];
    let mv = [0.25f32, -0.5, 0.125];
    let gv = [0.5f32, -0.75, 1.25, 0.125];

    let query = tensor(&qv, &[2, 2]).requires_grad(true).unwrap();
    let k = tensor(&kv, &[3, 2]).requires_grad(true).unwrap();
    let value = tensor(&vv, &[3, 2]).requires_grad(true).unwrap();
    let mask = tensor(&mv, &[3]).requires_grad(true).unwrap();

    let output = query
        .scaled_dot_product_attention_with(
            &k,
            &value,
            Some(&mask),
            AttentionOptions::new().with_scale(Some(0.5)),
        )
        .unwrap();

    let mut truth = [0.0f64; 4];
    let mut dq = [0.0f64; 4];
    let mut dk = [0.0f64; 6];
    let mut dv = [0.0f64; 6];
    let mut dm = [0.0f64; 3];

    for row in 0..2 {
        let scores: Vec<_> = (0..3)
            .map(|key| {
                (0..2)
                    .map(|dimension| {
                        f64::from(qv[row * 2 + dimension])
                            * f64::from(kv[key * 2 + dimension])
                            * 0.5
                    })
                    .sum::<f64>()
                    + f64::from(mv[key])
            })
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
        let probability: Vec<_> = scores
            .iter()
            .map(|score| (score - maximum).exp() / sum)
            .collect();

        let dp: Vec<_> = (0..3)
            .map(|key| {
                (0..2)
                    .map(|dimension| {
                        f64::from(gv[row * 2 + dimension]) * f64::from(vv[key * 2 + dimension])
                    })
                    .sum::<f64>()
            })
            .collect();

        let delta: f64 = probability
            .iter()
            .zip(&dp)
            .map(|(probability, dp)| probability * dp)
            .sum();

        for key in 0..3 {
            let ds = probability[key] * (dp[key] - delta);
            dm[key] += ds;
            for dimension in 0..2 {
                truth[row * 2 + dimension] += probability[key] * f64::from(vv[key * 2 + dimension]);
                dq[row * 2 + dimension] += ds * f64::from(kv[key * 2 + dimension]) * 0.5;
                dk[key * 2 + dimension] += ds * f64::from(qv[row * 2 + dimension]) * 0.5;
                dv[key * 2 + dimension] += probability[key] * f64::from(gv[row * 2 + dimension]);
            }
        }
    }

    let close = |actual: Vec<f32>, truth: &[f64]| {
        for (actual, truth) in actual.into_iter().zip(truth) {
            assert!(
                (f64::from(actual) - truth).abs() < 2e-6,
                "{actual} vs {truth}"
            );
        }
    };

    close(output.to_vec().unwrap(), &truth);
    let seed = tensor(&gv, &[2, 2]);
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    for (actual, truth) in [
        (&query, &dq[..]),
        (&k, &dk[..]),
        (&value, &dv[..]),
        (&mask, &dm[..]),
    ] {
        close(actual.grad().unwrap().to_vec().unwrap(), truth);
    }

    let first = query.grad().unwrap().to_vec::<f32>().unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    for (actual, first) in query
        .grad()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .zip(first)
    {
        assert_eq!(actual, first * 2.0);
    }
}

#[test]
fn masks_nonfinite_values_prescale_and_zero_depth_keep_defined_classes() {
    let query = tensor(&[1.0, -1.0], &[1, 2]).requires_grad(true).unwrap();
    let k = tensor(&[0.5, 1.0, -0.25, 0.75], &[2, 2])
        .requires_grad(true)
        .unwrap();
    let value = tensor(&[1.0, 2.0], &[2, 1]).requires_grad(true).unwrap();
    let mask = Tensor::from_slice(&[crate::Bool(0), crate::Bool(0)])
        .unwrap()
        .reshape(&[1, 2])
        .unwrap();

    let result = query
        .scaled_dot_product_attention_with(&k, &value, Some(&mask), AttentionOptions::new())
        .unwrap();

    assert_eq!(result.to_vec::<f32>().unwrap(), [0.0]);

    result
        .backward_with(BackwardOptions {
            seed: Some(tensor(&[1.0], &[1, 1])),
            retain: false,
        })
        .unwrap();

    assert_eq!(query.grad().unwrap().to_vec::<f32>().unwrap(), [0.0; 2]);

    // A row without a key is the empty sum: it reads no value, an infinite one included.
    let infinity = tensor(&[f32::INFINITY, 2.0], &[2, 1]);
    assert_eq!(
        query
            .scaled_dot_product_attention_with(&k, &infinity, Some(&mask), AttentionOptions::new())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits(),
        0
    );

    let large = tensor(&[1e20], &[1, 1]);
    assert_eq!(
        large
            .scaled_dot_product_attention_with(
                &large,
                &tensor(&[2.0, 3.0], &[1, 2]),
                None,
                AttentionOptions::new().with_scale(Some(1e-40))
            )
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [2.0, 3.0]
    );

    let empty = tensor(&[], &[2, 0]);
    let zero_keys = tensor(&[], &[3, 0]);
    let uniform = empty
        .scaled_dot_product_attention_with(
            &zero_keys,
            &tensor(&[1.0, 4.0, 7.0], &[3, 1]),
            None,
            AttentionOptions::new().with_scale(Some(f64::NAN)),
        )
        .unwrap();
    assert_eq!(uniform.to_vec::<f32>().unwrap(), [4.0, 4.0]);
}

#[test]
fn empty_boundary_preserves_unused_mask_and_signed_zero_seed_sum() {
    let query = tensor(&[1.0, 2.0], &[2, 1]).requires_grad(true).unwrap();
    let k = tensor(&[], &[0, 1]).requires_grad(true).unwrap();
    let value = tensor(&[], &[0, 2]).requires_grad(true).unwrap();
    let mask = tensor(&[], &[2, 0]).requires_grad(true).unwrap();

    let output = query
        .scaled_dot_product_attention_with(&k, &value, Some(&mask), AttentionOptions::new())
        .unwrap();

    assert_eq!(output.shape(), [2, 2]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [0.0; 4]);

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor(&[-1.0; 4], &[2, 2])),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        query
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        vec![(-0.0f32).to_bits(); 2]
    );
    assert!(mask.grad().is_none());
}

#[test]
fn broadcast_and_strided_operands_reduce_all_seeded_cotangents() {
    let query = tensor(&[0.25, -0.5, 1.0, 0.75], &[1, 2, 2])
        .requires_grad(true)
        .unwrap();
    let k = Tensor::from_iter(
        (0..12).map(|index| (index % 7) as f32 * 0.25 - 0.75),
        &[2, 2, 3],
    )
    .unwrap()
    .transpose(1, 2)
    .unwrap()
    .requires_grad(true)
    .unwrap();
    let value = tensor(&[1.0, -2.0, 0.5, 3.0, -1.0, 0.25], &[1, 3, 2])
        .requires_grad(true)
        .unwrap();
    let mask = tensor(&[0.25, -0.5, 0.125], &[3])
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_iter(
        (0..8).map(|index| (index % 5) as f32 * 0.25 - 0.5),
        &[2, 2, 2],
    )
    .unwrap()
    .transpose(0, 2)
    .unwrap();

    let output = query
        .scaled_dot_product_attention_with(&k, &value, Some(&mask), AttentionOptions::new())
        .unwrap();
    let actual_output = output.to_vec::<f32>().unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    let mut expected_q = [0.0f32; 4];
    let mut expected_v = [0.0f32; 6];
    let mut expected_mask = [0.0f32; 3];
    let mut expected_k = Vec::new();

    for batch in 0..2 {
        let qb = query.detach().requires_grad(true).unwrap();
        let kb = k
            .select(0, batch)
            .unwrap()
            .detach()
            .requires_grad(true)
            .unwrap();
        let vb = value.detach().requires_grad(true).unwrap();
        let mb = mask.detach().requires_grad(true).unwrap();

        let y = qb
            .scaled_dot_product_attention_with(&kb, &vb, Some(&mb), AttentionOptions::new())
            .unwrap();

        assert_eq!(
            y.to_vec::<f32>().unwrap(),
            actual_output[batch as usize * 4..batch as usize * 4 + 4]
        );

        y.backward_with(BackwardOptions {
            seed: Some(seed.select(0, batch).unwrap().unsqueeze(0).unwrap()),
            retain: false,
        })
        .unwrap();

        for (sum, value) in expected_q
            .iter_mut()
            .zip(qb.grad().unwrap().to_vec::<f32>().unwrap())
        {
            *sum += value;
        }
        for (sum, value) in expected_v
            .iter_mut()
            .zip(vb.grad().unwrap().to_vec::<f32>().unwrap())
        {
            *sum += value;
        }
        for (sum, value) in expected_mask
            .iter_mut()
            .zip(mb.grad().unwrap().to_vec::<f32>().unwrap())
        {
            *sum += value;
        }

        expected_k.extend(kb.grad().unwrap().to_vec::<f32>().unwrap());
    }

    for (actual, expected) in [
        (&query, &expected_q[..]),
        (&k, &expected_k[..]),
        (&value, &expected_v[..]),
        (&mask, &expected_mask[..]),
    ] {
        for (actual, expected) in actual
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .zip(expected)
        {
            assert!((actual - expected).abs() < 2e-6);
        }
    }
}

#[test]
fn value_only_demand_drops_value_snapshot_and_worker_failure_is_transactional() {
    use crate::gradtrack::{RequestedInputs, SaveKind, SavedOrigin};

    let attributes = super::Attention {
        options: AttentionOptions::new().packed(),
        mask: super::MaskKind::None,
    };

    assert_eq!(
        super::backward::save(
            &attributes,
            RequestedInputs::from_ordinals(&[2]),
            SavedOrigin::input(2)
        ),
        SaveKind::Layout
    );

    let query = tensor(&[0.25, -0.5, 1.0, 0.75], &[2, 2]);
    let k = tensor(&[0.5, -1.0, 0.0, 0.25, 1.5, 0.5], &[3, 2]);
    let value = tensor(&[1.0, -2.0, 0.5, 3.0, -1.0, 0.25], &[3, 2])
        .requires_grad(true)
        .unwrap();

    let output = query.scaled_dot_product_attention(&k, &value).unwrap();
    let seed = tensor(&[0.5, -0.75, 1.25, 0.125], &[2, 2]);

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    let previous = value.grad().unwrap().to_vec::<f32>().unwrap();

    crate::ops::shared::adjoint::schedule::arm_adjoint_worker_panic();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        output.backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
    }));

    assert!(failed.is_err());
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), previous);

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        value.grad().unwrap().to_vec::<f32>().unwrap(),
        previous.iter().map(|value| value * 2.0).collect::<Vec<_>>()
    );
}

#[test]
fn empty_broadcast_prefix_never_multiplies_unrepresentable_nonzero_extents() {
    let huge = usize::MAX / 16;
    let shape = [huge, huge, 0, 1, 0];
    let query = Tensor::zeros(&shape).unwrap().requires_grad(true).unwrap();
    let key = Tensor::zeros(&shape).unwrap().requires_grad(true).unwrap();
    let value = Tensor::zeros(&[1, 1, 1, 1, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = query.scaled_dot_product_attention(&key, &value).unwrap();

    assert_eq!(output.shape(), [huge, huge, 0, 1, 1]);
    assert!(output.to_vec::<f32>().unwrap().is_empty());

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::zeros(output.shape()).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(query.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
    assert!(key.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [0.0]);
}

#[test]
fn captured_nonempty_operation_checks_branch_transition_and_public_method_retraces() {
    let query = tensor(&[1.0, 2.0], &[2, 1]).requires_grad(true).unwrap();
    let captured = super::Attention {
        options: AttentionOptions::new().packed(),
        mask: super::MaskKind::Float,
    };
    let key = tensor(&[0.5], &[1, 1]);
    let value = tensor(&[2.0, 3.0], &[1, 2]);
    let mask = Tensor::zeros(&[2, 1]).unwrap();

    let (prior, _) = query
        .apply_inputs(captured, &[&key, &value, &mask])
        .unwrap();

    assert_eq!(prior.to_vec::<f32>().unwrap(), [2.0, 3.0, 2.0, 3.0]);

    let key = tensor(&[], &[0, 1]);
    let value = tensor(&[], &[0, 2]);
    let mask = Tensor::zeros(&[2, 0]).unwrap().requires_grad(true).unwrap();

    let error = query
        .apply_inputs(captured, &[&key, &value, &mask])
        .err()
        .unwrap();

    assert_eq!(error.kind(), crate::ErrorKind::Shape);
    assert!(error.to_string().contains("retracing"));

    let fresh = query
        .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
        .unwrap();
    assert_eq!(fresh.shape(), [2, 2]);

    fresh
        .backward_with(BackwardOptions {
            seed: Some(Tensor::ones(&[2, 2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(mask.grad().is_none());
}

#[test]
fn retained_attention_uses_original_operand_and_mask_snapshots_after_rebinds() {
    let query = tensor(&[0.25, -0.5, 1.0, 0.75], &[2, 2])
        .requires_grad(true)
        .unwrap();
    let mut key = tensor(&[0.5, -1.0, 0.0, 0.25, 1.5, 0.5], &[3, 2]);
    let mut value = tensor(&[1.0, -2.0, 0.5, 3.0, -1.0, 0.25], &[3, 2]);
    let mut mask = tensor(&[0.25, -0.5, 0.125], &[3]);

    let output = query
        .scaled_dot_product_attention_with(&key, &value, Some(&mask), AttentionOptions::new())
        .unwrap();
    let seed = tensor(&[0.5, -0.75, 1.25, 0.125], &[2, 2]);

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    let previous = query.grad().unwrap().to_vec::<f32>().unwrap();
    query.zero_grad().unwrap();

    key.add_(&tensor(&[0.5, -0.75, 1.25, 0.25, -2.0, 3.0], &[3, 2]))
        .unwrap();
    value
        .add_(&tensor(&[-1.25, 0.0, 0.5, 2.0, -0.5, 4.0], &[3, 2]))
        .unwrap();
    mask.add_(&tensor(&[0.5, -2.0, 1.0], &[3])).unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(query.grad().unwrap().to_vec::<f32>().unwrap(), previous);
}

#[test]
fn a_zero_gradient_under_a_negative_scale_is_published_as_positive_zero() {
    let query = tensor(&[1.0], &[1, 1]).requires_grad(true).unwrap();
    let key = tensor(&[1.0], &[1, 1]);
    let value = tensor(&[1.0], &[1, 1]);

    let output = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            AttentionOptions::new().with_scale(Some(-1.0)),
        )
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor(&[0.0], &[1, 1])),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        query.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        0
    );
}
