//! Class-index loss checks: ignored labels sanitized before the gather, rejected arguments, and
//! the KL-style loss with zero-probability, non-finite and planted-fault targets.
mod support;

use train_station::Tensor;
use train_station_examples::losses::{
    ClassLossOptions, cross_entropy_terms, cross_entropy_with, kl_div_elements, kl_div_loss,
};

use support::loss_inputs::{ROWS, labels, logits_leaf};
use support::{
    assert_close, assert_detected, assert_gradient, gradient_values, numeric_gradient, values, wide,
};

#[test]
fn ignored_labels_are_sanitized_before_gather_and_bad_labels_stay_loud() {
    let logits = logits_leaf(&ROWS[..9], &[3, 3]);
    let classes = [1i64, -100, 2];
    let target = labels(&classes, &[3]);
    let ignoring = ClassLossOptions {
        ignore_index: Some(-100),
        ..ClassLossOptions::default()
    };

    let correct = cross_entropy_terms(&logits, &target, &ignoring)
        .unwrap()
        .losses
        .to_vec::<f32>()
        .is_ok();

    // Planted fault: gather first and mask afterwards. The -100 label is read by gather.
    let naive = logits
        .log_softmax(1)
        .unwrap()
        .gather(1, &target.unsqueeze(1).unwrap())
        .and_then(|picked| picked.to_vec::<f32>());
    assert_detected("mask after gather", (correct, naive.is_ok()));

    // With ignore_index None the same label is an index error, and so is a label out of range
    // that is not the ignore index; neither is silently dropped.
    let nothing_ignored = ClassLossOptions {
        ignore_index: None,
        ..ClassLossOptions::default()
    };
    let unignored = cross_entropy_terms(&logits, &target, &nothing_ignored).unwrap();
    assert!(
        unignored.losses.to_vec::<f32>().is_err(),
        "-100 with ignore_index None"
    );

    let beyond = labels(&[1, 3, 2], &[3]);
    let terms = cross_entropy_terms(&logits, &beyond, &ignoring).unwrap();
    assert!(
        terms.losses.to_vec::<f32>().is_err(),
        "label 3 of 3 classes"
    );
    assert!(terms.mean().and_then(|mean| mean.to_vec::<f32>()).is_err());

    // An ignored sample's logits never reach the result, however large.
    let wild = [2.0f32, 1.0, 0.0, 9.0e4, -9.0e4, 3.0, 0.5, 0.5, 0.5];
    let tame = [2.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5];

    let value = |data: &[f32]| {
        let logits = logits_leaf(data, &[3, 3]);
        let loss = cross_entropy_with(&logits, &target, &ignoring).unwrap();
        loss.backward().unwrap();
        (values(&loss), gradient_values(&logits))
    };

    let (wild_loss, wild_gradient) = value(&wild);
    let (tame_loss, tame_gradient) = value(&tame);

    assert_eq!(wild_loss, tame_loss);
    assert_eq!(wild_gradient, tame_gradient);
    assert_eq!(&wild_gradient[3..6], [0.0; 3]);
}

#[test]
fn invalid_arguments_are_rejected_before_any_value_is_read() {
    let logits = logits_leaf(&ROWS[..9], &[3, 3]);
    let target = labels(&[0, 1, 2], &[3]);

    for smoothing in [-0.1f32, 1.5, f32::NAN] {
        let options = ClassLossOptions {
            label_smoothing: smoothing,
            ..ClassLossOptions::default()
        };
        assert!(
            cross_entropy_with(&logits, &target, &options).is_err(),
            "smoothing {smoothing}"
        );
    }

    let short = Tensor::from_slice(&[1.0f32, 1.0]).unwrap();
    let options = ClassLossOptions {
        weights: Some(&short),
        ..ClassLossOptions::default()
    };
    assert!(
        cross_entropy_with(&logits, &target, &options).is_err(),
        "weights length"
    );
    let float_labels = Tensor::from_slice(&[0.0f32, 1.0, 2.0]).unwrap();
    assert!(cross_entropy_with(&logits, &float_labels, &ClassLossOptions::default()).is_err());
    let wrong_shape = labels(&[0, 1], &[2]);
    assert!(cross_entropy_with(&logits, &wrong_shape, &ClassLossOptions::default()).is_err());
    let vector = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert!(
        cross_entropy_with(&vector, &labels(&[0], &[1]), &ClassLossOptions::default()).is_err()
    );
}

fn log_of(probabilities: &[f32]) -> Vec<f32> {
    probabilities
        .iter()
        .map(|value| value.max(1e-30).ln())
        .collect()
}

#[test]
fn kl_values_and_gradients_with_zero_probability_targets() {
    // [batch 2, classes 3]; row 0 has a zero target. KL(p || q) = sum p (ln p - ln q).
    let target_values = [0.5f32, 0.0, 0.5, 0.2, 0.3, 0.5];
    let model_values = [0.25f32, 0.25, 0.5, 0.4, 0.4, 0.2];
    let log_input = logits_leaf(&log_of(&model_values), &[2, 3]);
    let target = Tensor::from_slice(&target_values)
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();

    let each = kl_div_elements(&log_input, &target).unwrap();
    let (input_wide, target_wide) = (wide(&log_input), wide(&target));

    let term = |input: f64, probability: f64| {
        if probability == 0.0 {
            0.0
        } else {
            probability * (probability.ln() - input)
        }
    };

    let want: Vec<f64> = input_wide
        .iter()
        .zip(&target_wide)
        .map(|(input, probability)| term(*input, *probability))
        .collect();

    assert_close(&values(&each), &want, "kl none");
    assert_eq!(values(&each)[1], 0.0);

    let loss = kl_div_loss(&log_input, &target).unwrap();
    assert_close(
        &values(&loss),
        &[want.iter().sum::<f64>() / 2.0],
        "batchmean",
    );
    loss.backward().unwrap();

    // d/d log q = -p / batch (0 for p = 0), checked against central differences too.
    let expected: Vec<f64> = target_wide
        .iter()
        .map(|probability| -probability / 2.0)
        .collect();
    assert_close(&gradient_values(&log_input), &expected, "kl gradient");

    let function = |point: &[f64]| {
        point
            .iter()
            .zip(&target_wide)
            .map(|(input, probability)| term(*input, *probability))
            .sum::<f64>()
            / 2.0
    };

    assert_gradient(
        &gradient_values(&log_input),
        &numeric_gradient(&function, &input_wide),
        "kl difference",
    );

    // Gradient with respect to the target at its positive entries: (ln p + 1 - ln q) / batch.
    let tracked = Tensor::from_slice(&target_values)
        .unwrap()
        .reshape(&[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    kl_div_loss(&log_input.detach(), &tracked)
        .unwrap()
        .backward()
        .unwrap();

    let expected: Vec<f64> = target_wide
        .iter()
        .zip(&input_wide)
        .map(|(probability, input)| {
            if *probability == 0.0 {
                0.0
            } else {
                (probability.ln() + 1.0 - input) / 2.0
            }
        })
        .collect();

    assert_close(
        &gradient_values(&tracked),
        &expected,
        "kl target gradient (0 at p = 0)",
    );

    // Equal distributions have zero divergence; the divergence is never negative.
    let same = Tensor::from_slice(&log_of(&target_values[3..])).unwrap();
    let probabilities = Tensor::from_slice(&target_values[3..]).unwrap();
    assert_close(
        &values(&kl_div_loss(&same, &probabilities).unwrap()),
        &[0.0],
        "identical",
    );
    assert!(values(&loss)[0] >= 0.0);
}

#[test]
fn a_selected_away_log_of_zero_is_no_error_but_poisons_the_gradient_until_sanitized() {
    // `log(0)` is `-inf` and no error (the documented domain behaviour), so the value
    // of a selection that discards it is fine; the discarded branch still receives a zero
    // cotangent that meets the infinite derivative `1 / 0`, and `0 * inf` is NaN in the leaf's
    // gradient. Sanitizing the operand first (recipe 1.2 of the numerics guide) keeps it finite.
    let zero = Tensor::scalar(0.0f32).unwrap();
    let one = Tensor::scalar(1.0f32).unwrap();
    let x = logits_leaf(&[0.0, 2.0], &[2]);
    let positive = x.gt(&zero).unwrap();
    let naive = x.log().unwrap().where_cond(&positive, &zero).unwrap();

    assert_close(&values(&naive), &[0.0, 2.0f64.ln()], "naive value");

    naive.sum().unwrap().backward().unwrap();
    assert!(
        gradient_values(&x)[0].is_nan(),
        "the discarded log(0) poisons the gradient"
    );

    let x = logits_leaf(&[0.0, 2.0], &[2]);
    let positive = x.gt(&zero).unwrap();
    let safe = x.where_cond(&positive, &one).unwrap();
    let sanitized = safe.log().unwrap().where_cond(&positive, &zero).unwrap();

    assert_close(&values(&sanitized), &[0.0, 2.0f64.ln()], "sanitized value");

    sanitized.sum().unwrap().backward().unwrap();
    assert_close(&gradient_values(&x), &[0.0, 0.5], "sanitized gradient");
}

#[test]
fn kl_zero_probability_log_operand_is_sanitized_before_log() {
    // A zero target against a log probability of -inf (a masked class): finite value and gradient.
    let log_input = logits_leaf(&[f32::NEG_INFINITY, -0.5, -1.0], &[1, 3]);
    let target = Tensor::from_slice(&[0.0f32, 0.6, 0.4])
        .unwrap()
        .reshape(&[1, 3])
        .unwrap();

    let loss = kl_div_loss(&log_input, &target).unwrap();
    let want = 0.6 * (0.6f64.ln() + 0.5) + 0.4 * (0.4f64.ln() + 1.0);
    assert_close(&values(&loss), &[want], "masked class");

    loss.backward().unwrap();
    assert_close(
        &gradient_values(&log_input),
        &[0.0, -0.6, -0.4],
        "masked gradient",
    );

    // Planted fault: log(target) without replacing the zero first is -inf, and 0 * -inf is NaN.
    let finite = |tensor: Tensor| {
        tensor
            .to_vec::<f32>()
            .is_ok_and(|data| data.iter().all(|value| value.is_finite()))
    };

    let zero_target = Tensor::from_slice(&[0.0f32, 0.5, 0.5]).unwrap();
    let input = Tensor::from_slice(&[-0.3f32, -0.5, -1.0]).unwrap();
    let correct = finite(kl_div_elements(&input, &zero_target).unwrap());
    let naive = zero_target
        .mul(&zero_target.log().and_then(|log| log.sub(&input)).unwrap())
        .unwrap();

    assert_detected("log before sanitizing", (correct, finite(naive)));

    // A negative probability gives NaN in its own element and no error (`log(-0.1)` is NaN, as the
    // `xlogy` of PyTorch's `kl_div` is: the documented domain behaviour), and a NaN
    // target stays NaN: neither is hidden, and the other elements keep their values.
    let negative = Tensor::from_slice(&[-0.1f32, 0.6, 0.5]).unwrap();
    let terms = values(&kl_div_elements(&input, &negative).unwrap());
    assert!(terms[0].is_nan());
    assert!(terms[1..].iter().all(|value| value.is_finite()));

    let nan = Tensor::from_slice(&[f32::NAN, 0.5, 0.5]).unwrap();
    assert!(values(&kl_div_elements(&input, &nan).unwrap())[0].is_nan());
}

/// Both demand slots under one signed seed: `backward` of `-2 * sum(kl_div_elements)` gives
/// `d/d log_input = 2 p` and `d/d p = -2 (ln p + 1 - log_input)` for `p > 0`.
#[test]
fn kl_zero_target_against_nonfinite_log_input_keeps_value_and_both_slots_zero() {
    // Row 0: a zero target against -inf, +inf and NaN log probabilities; row 1: a zero target
    // against a finite one and two positive targets. PyTorch's `xlogy(p, p) - p * input` is NaN
    // for the first three (`0 * +-inf`, `0 * NaN`); the sanitized contract keeps them 0.
    let log_input = logits_leaf(
        &[f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.5, -1.0, -2.0],
        &[2, 3],
    );
    let target = logits_leaf(&[0.0, 0.0, 0.0, 0.0, 0.25, 0.75], &[2, 3]);

    let terms = kl_div_elements(&log_input, &target).unwrap();
    let positive = |probability: f64, input: f64| probability * (probability.ln() - input);
    assert_close(
        &values(&terms),
        &[
            0.0,
            0.0,
            0.0,
            0.0,
            positive(0.25, -1.0),
            positive(0.75, -2.0),
        ],
        "zero targets are 0 against any log probability",
    );

    let seed = Tensor::scalar(-2.0f32).unwrap();
    terms.sum().unwrap().mul(&seed).unwrap().backward().unwrap();
    assert_close(
        &gradient_values(&log_input),
        &[0.0, 0.0, 0.0, 0.0, 0.5, 1.5],
        "log_input slot: 2 p, finite where p = 0",
    );
    assert_close(
        &gradient_values(&target),
        &[
            0.0,
            0.0,
            0.0,
            0.0,
            -2.0 * (0.25f64.ln() + 1.0 + 1.0),
            -2.0 * (0.75f64.ln() + 1.0 + 2.0),
        ],
        "target slot: 0 at p = 0 (PyTorch's 0 / 0 is NaN there), the smooth slope elsewhere",
    );

    // The value-only PyTorch composition `xlogy(p, p) - p * input` is reachable with public
    // operations: it agrees wherever the input is finite and is NaN exactly where the contract
    // sanitizes a zero target against a nonfinite input. No target-slot compatibility path
    // exists: PyTorch's target derivative at p = 0 is NaN, which the contract refuses.
    let raw = |input: &Tensor, probability: &Tensor| {
        let impossible = probability.eq(&Tensor::scalar(0.0f32).unwrap()).unwrap();
        let safe = Tensor::scalar(1.0f32)
            .unwrap()
            .where_cond(&impossible, probability)
            .unwrap();
        let xlogy = probability.mul(&safe.log().unwrap()).unwrap();
        values(&xlogy.sub(&probability.mul(input).unwrap()).unwrap())
    };

    let (input, probability) = (log_input.detach(), target.detach());
    let pytorch = raw(&input, &probability);
    let contract = values(&terms);

    for index in [3, 4, 5] {
        assert_eq!(pytorch[index].to_bits(), contract[index].to_bits());
    }

    assert!(pytorch[..3].iter().all(|value| value.is_nan()));
}

#[test]
fn kl_negative_and_nan_targets_are_nan_in_their_own_element_only() {
    // seed -2: d/d log_input = 2 p is finite for a negative target; the target derivative of a
    // negative or NaN target is NaN (`log` of it), PyTorch's `xlogy` gives NaN there too.
    let log_input = logits_leaf(&[-0.3, -0.5, -1.0, -0.7], &[4]);
    let target = logits_leaf(&[-0.1, 0.6, f32::NAN, 0.5], &[4]);

    let terms = kl_div_elements(&log_input, &target).unwrap();
    let each = values(&terms);

    assert!(each[0].is_nan() && each[2].is_nan());
    assert_close(
        &[each[1], each[3]],
        &[0.6 * (0.6f64.ln() + 0.5), 0.5 * (0.5f64.ln() + 0.7)],
        "positive neighbors keep their values",
    );

    let seed = Tensor::scalar(-2.0f32).unwrap();
    terms.sum().unwrap().mul(&seed).unwrap().backward().unwrap();

    let on_input = gradient_values(&log_input);
    assert_close(
        &[on_input[0], on_input[1], on_input[3]],
        &[-0.2, 1.2, 1.0],
        "input slot",
    );
    assert!(
        on_input[2].is_nan(),
        "a NaN target poisons its own input slot"
    );

    let on_target = gradient_values(&target);
    assert!(on_target[0].is_nan() && on_target[2].is_nan());
    assert_close(
        &[on_target[1], on_target[3]],
        &[
            -2.0 * (0.6f64.ln() + 1.0 + 0.5),
            -2.0 * (0.5f64.ln() + 1.0 + 0.7),
        ],
        "positive neighbors keep their target slope",
    );
}

#[test]
fn kl_scalar_empty_and_rank_three_reductions() {
    // Rank 0 counts as one sample: the loss is the element and d/d log_input = -p.
    let input = Tensor::scalar(-0.5f32)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let probability = Tensor::scalar(0.6f32).unwrap();
    let loss = kl_div_loss(&input, &probability).unwrap();

    assert!(loss.shape().is_empty());
    assert_close(&values(&loss), &[0.6 * (0.6f64.ln() + 0.5)], "scalar value");

    loss.backward().unwrap();
    assert_close(&gradient_values(&input), &[-0.6], "scalar gradient");

    // [2, 2, 2]: batchmean divides the whole sum by axis 0 only, not by the element count.
    let model = [0.1f32, 0.4, 0.2, 0.3, 0.25, 0.25, 0.3, 0.2];
    let truth = [0.0f32, 0.5, 0.2, 0.3, 0.25, 0.25, 0.4, 0.1];
    let log_input = logits_leaf(&log_of(&model), &[2, 2, 2]);
    let target = Tensor::from_slice(&truth)
        .unwrap()
        .reshape(&[2, 2, 2])
        .unwrap();

    let terms = kl_div_elements(&log_input, &target).unwrap();
    assert_eq!(terms.shape(), [2, 2, 2]);
    let sum: f64 = values(&terms).iter().map(|value| f64::from(*value)).sum();
    let loss = kl_div_loss(&log_input, &target).unwrap();
    assert_close(&values(&loss), &[sum / 2.0], "rank-three batchmean");

    loss.backward().unwrap();
    let expected: Vec<f64> = truth
        .iter()
        .map(|probability| -f64::from(*probability) / 2.0)
        .collect();

    assert_close(
        &gradient_values(&log_input),
        &expected,
        "rank-three gradient",
    );

    // An empty batch is not silently safe: the sum is 0 and the divisor is 0, so IEEE gives NaN,
    // and the element tensor keeps its empty shape.
    let empty_input = Tensor::from_slice::<f32>(&[])
        .unwrap()
        .reshape(&[0, 3])
        .unwrap();
    let empty_target = Tensor::from_slice::<f32>(&[])
        .unwrap()
        .reshape(&[0, 3])
        .unwrap();

    assert_eq!(
        kl_div_elements(&empty_input, &empty_target)
            .unwrap()
            .shape(),
        [0, 3]
    );
    assert!(values(&kl_div_loss(&empty_input, &empty_target).unwrap())[0].is_nan());
}

#[test]
fn kl_planted_faults_in_the_zero_target_contract_are_detected() {
    let input = Tensor::from_slice(&[f32::NEG_INFINITY, -0.5]).unwrap();
    let probabilities = [0.0f32, 0.5];
    let finite = |tensor: &Tensor| values(tensor).iter().all(|value| value.is_finite());
    let slot_is_finite = |build: &dyn Fn(&Tensor) -> Tensor| {
        let target = logits_leaf(&probabilities, &[2]);
        build(&target).sum().unwrap().backward().unwrap();
        gradient_values(&target)
            .iter()
            .all(|value| value.is_finite())
    };

    let zero = Tensor::scalar(0.0f32).unwrap();
    let one = Tensor::scalar(1.0f32).unwrap();

    // Fault 1: the operand is sanitized but the term is not selected to 0 afterwards, so
    // 0 * (0 - -inf) is NaN in the value.
    let unselected = |target: &Tensor| {
        let impossible = target.eq(&zero).unwrap();
        let safe = one.where_cond(&impossible, target).unwrap();
        target
            .mul(&safe.log().unwrap().sub(&input).unwrap())
            .unwrap()
    };

    let target = Tensor::from_slice(&probabilities).unwrap();
    assert_detected(
        "term not selected to zero",
        (
            finite(&kl_div_elements(&input, &target).unwrap()),
            finite(&unselected(&target)),
        ),
    );

    // Fault 2: the term is selected to 0 but the operand is not sanitized, so the discarded
    // `log(0)` meets a zero cotangent and poisons the target slot with 0 * inf.
    let unsanitized = |target: &Tensor| {
        let impossible = target.eq(&zero).unwrap();
        let term = target
            .mul(&target.log().unwrap().sub(&input).unwrap())
            .unwrap();
        zero.where_cond(&impossible, &term).unwrap()
    };

    let contract = |target: &Tensor| kl_div_elements(&input, target).unwrap();
    assert_detected(
        "operand not sanitized",
        (slot_is_finite(&contract), slot_is_finite(&unsanitized)),
    );

    // Fault 3 (the composition without the sanitized operand): the target is sanitized and the
    // term selected, but the discarded branch still carries `log_input = -inf`, whose `0 * inf`
    // poisons the target slot.
    let input_unsanitized = |target: &Tensor| {
        let impossible = target.eq(&zero).unwrap();
        let safe = one.where_cond(&impossible, target).unwrap();
        let term = target
            .mul(&safe.log().unwrap().sub(&input).unwrap())
            .unwrap();
        zero.where_cond(&impossible, &term).unwrap()
    };

    assert_detected(
        "log input not sanitized",
        (
            slot_is_finite(&contract),
            slot_is_finite(&input_unsanitized),
        ),
    );
}
