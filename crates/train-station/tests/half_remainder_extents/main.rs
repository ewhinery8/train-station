//! R03.03b04c: F16 and BF16 `remainder` and `remainder_` at the shape, class, state and schedule
//! limits that `half_remainder.rs`, `half_dtypes/main.rs` and the validation fixtures leave out.
//! ATen has one half floor-remainder body (`mod = fmod(a, b)`, then `mod + b` when the modulus is
//! nonzero and its sign differs from the divisor's), so unlike `div_trunc` there is no
//! single-element class: a rank-zero divisor takes the general path, and a rank-zero wider float
//! beside a dimensioned half is narrowed to the half first. Here are a result of rank nine, the
//! empty shapes, the refusal of an invalid broadcast, overflow, subnormal and signed-zero
//! quotients, zero, infinite and NaN operands, the in-place overflow, alias, generation and
//! failure state, the divisor gradient `-seed * floor_quotient` under signed, special and
//! saturating seeds with requested slots, the original-divisor class of a tracked rank-zero
//! divisor, and the bitwise equality of every forced kernel tier and of one and four workers
//! with operands built inside the runtime that runs the call.
#![allow(clippy::min_ident_chars)]
mod common;
mod schedules;

use train_station::{BackwardOptions, ErrorKind, F32_DTYPE, Tensor, TensorError, no_grad};

use common::{INFINITY, NAN, assert_lanes, canonical, dtype, half, limits, model, staged, widen};

const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

#[test]
fn a_rank_nine_result_matches_the_model_and_a_one_element_divisor_takes_the_same_class() {
    let left = [
        7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INFINITY,
    ];
    let right = [
        2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INFINITY, -INFINITY, 7.0, 0.0,
    ];
    for brain in [false, true] {
        let dividend = half(&left, &LEFT_SHAPE, brain);
        let divisor = half(&right, &RIGHT_SHAPE, brain);
        let result = dividend.remainder(&divisor).unwrap();
        assert_eq!(result.shape(), RESULT_SHAPE);
        assert_eq!(result.dtype().identity(), dtype(brain).identity());
        assert_eq!(
            canonical(&result),
            canonical(&staged(&dividend, &divisor, brain))
        );

        // Every result position against the model, through the broadcast index of both sides.
        let left_values = widen(&dividend).to_vec::<f32>().unwrap();
        let right_values = widen(&divisor).to_vec::<f32>().unwrap();
        let expected: Vec<f32> = (0..72)
            .map(|index| {
                // Result axes (2, 2, 3, 1, 2, 1, 1, 1, 3): a, b, c, e, g; strides over 2,2,3,2,3.
                let (a, rest) = (index / 36, index % 36);
                let (b, rest) = (rest / 18, rest % 18);
                let (c, rest) = (rest / 6, rest % 6);
                let (e, g) = (rest / 3, rest % 3);
                let first = (a * 3 + c) * 2 + e;
                let second = (b * 2 + e) * 3 + g;
                model(left_values[first], right_values[second], brain)
            })
            .collect();
        assert_lanes(&result, &expected, "rank nine");

        // A divisor of one element at rank nine, and a rank-zero one, have no class of their own.
        for shape in [&[1usize; 9][..], &[][..]] {
            let one = half(&[3.0], shape, brain);
            let result = dividend.remainder(&one).unwrap();
            assert_eq!(result.shape(), LEFT_SHAPE);
            let wanted: Vec<f32> = left_values
                .iter()
                .map(|value| model(*value, 3.0, brain))
                .collect();
            assert_lanes(&result, &wanted, "one element");
            assert_eq!(
                canonical(&result),
                canonical(&staged(&dividend, &one, brain))
            );
        }
    }
}

#[test]
fn the_empty_shapes_give_an_empty_result_and_shaped_gradients() {
    let shapes: [(&[usize], &[usize], &[usize]); 4] = [
        (&[0], &[1], &[0]),
        (&[2, 0], &[2, 1], &[2, 0]),
        (&[0, 3], &[1, 3], &[0, 3]),
        (&[], &[0, 2], &[0, 2]),
    ];
    for brain in [false, true] {
        for (left_shape, right_shape, result_shape) in shapes {
            let count = |shape: &[usize]| shape.iter().product::<usize>();
            let left = half(&vec![7.5; count(left_shape)], left_shape, brain)
                .requires_grad(true)
                .unwrap();
            let right = half(&vec![0.5; count(right_shape)], right_shape, brain)
                .requires_grad(true)
                .unwrap();

            let result = left.remainder(&right).unwrap();
            assert_eq!(result.shape(), result_shape, "{left_shape:?}");
            assert_eq!(result.dtype().identity(), dtype(brain).identity());
            assert!(canonical(&result).is_empty());
            result.sum().unwrap().backward().unwrap();

            for (operand, shape) in [(&left, left_shape), (&right, right_shape)] {
                let gradient = operand.grad().expect("a present gradient");
                assert_eq!(gradient.shape(), shape, "{left_shape:?}");
                assert_eq!(gradient.dtype().identity(), dtype(brain).identity());
                assert!(canonical(&gradient).iter().all(|bits| *bits == 0));
            }
        }
    }
}

#[test]
fn an_invalid_broadcast_is_a_shape_error_and_in_place_keeps_the_target() {
    for brain in [false, true] {
        let left = half(&[1.0, 2.0], &[2], brain);
        let right = half(&[1.0, 2.0, 3.0], &[3], brain);
        let error = left.remainder(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);

        let mut target = left.clone();
        let error = target.remainder_(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert_eq!(canonical(&target), canonical(&left));
    }
}

/// A result beyond the finite range cannot occur (the remainder is smaller than the divisor), so
/// the largest finite dividend over a subnormal divisor is an exact small remainder, an infinite
/// quotient is no hazard, a subnormal operand keeps its sign and magnitude, and `x % 0`, `inf % x`
/// and NaN are NaN; a finite dividend over an infinity is the dividend or, across zero, the
/// infinity of the divisor's sign.
#[test]
fn overflowing_quotients_subnormals_signed_zeros_and_ieee_classes_follow_the_model() {
    for brain in [false, true] {
        let (largest, tiny) = limits(brain);
        let dividends = [
            largest,
            -largest,
            largest,
            0.5 * largest,
            tiny,
            -tiny,
            tiny,
            1.0,
            -1.0,
            -0.0,
            0.0,
            -0.0,
            0.0,
            1.0,
            -1.0,
            INFINITY,
            -INFINITY,
            NAN,
            2.0,
            5.5,
            -5.5,
            4.0,
            -4.0,
        ];
        let divisors = [
            tiny, tiny, -tiny, 0.5, 2.0, 2.0, -3.0, tiny, tiny, 3.0, -3.0, 0.0, -0.0, 0.0, -0.0,
            3.0, 3.0, 1.0, NAN, -INFINITY, INFINITY, 2.0, -2.0,
        ];
        let left = half(&dividends, &[dividends.len()], brain);
        let vector = half(&divisors, &[divisors.len()], brain);
        let result = left.remainder(&vector).unwrap();

        let expected: Vec<f32> = dividends
            .iter()
            .zip(&divisors)
            .map(|(&a, &b)| model(a, b, brain))
            .collect();

        assert_lanes(&result, &expected, "general");
        assert_eq!(
            canonical(&result),
            canonical(&staged(&left, &vector, brain))
        );

        // Literal cells: exact multiples keep the dividend's zero sign, a zero divisor and an
        // infinite dividend are NaN, a finite value over an infinity is itself or the infinity.
        let literal = |dividend: f32, divisor: f32| {
            let value = half(&[dividend], &[1], brain);
            let result = value.remainder(&half(&[divisor], &[1], brain)).unwrap();
            widen(&result).to_vec::<f32>().unwrap()[0]
        };

        assert_eq!(literal(-4.0, 2.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(literal(4.0, -2.0).to_bits(), 0.0f32.to_bits());
        assert!(literal(1.0, 0.0).is_nan() && literal(1.0, -0.0).is_nan());
        assert!(literal(INFINITY, 3.0).is_nan() && literal(NAN, 1.0).is_nan());
        assert_eq!(literal(2.0, INFINITY), 2.0);
        assert_eq!(literal(-2.0, INFINITY), INFINITY);
        assert_eq!(literal(2.0, -INFINITY), -INFINITY);
        assert_eq!(literal(-2.0, -INFINITY), -2.0);

        // The largest finite value over the smallest subnormal is an exact multiple: a zero that
        // keeps the dividend's sign, never corrected.
        assert_eq!(literal(largest, tiny).to_bits(), 0.0f32.to_bits());
        assert_eq!(literal(-largest, tiny).to_bits(), (-0.0f32).to_bits());
        assert_eq!(literal(tiny, 2.0), tiny);
        assert_eq!(literal(-tiny, 2.0), 2.0);
    }
}

/// A rank-zero wider float beside a dimensioned half is narrowed to the half before the
/// remainder, and a rank-zero half divisor gives the same lanes: the single-element and
/// original-value classes of `div_floor` do not exist in the forward value.
#[test]
fn a_rank_zero_wider_divisor_is_narrowed_to_the_half_first() {
    for brain in [false, true] {
        let dividends = [100.0, -100.0, 7.0, -7.0, 0.3, 1.0e-3, 65_000.0, -0.0];
        let left = half(&dividends, &[dividends.len()], brain);
        for divisor in [0.1f32, -0.7, 3.3] {
            let wide = Tensor::scalar(divisor).unwrap();
            let narrow = half(&[divisor], &[], brain);
            let result = left.remainder(&wide).unwrap();
            assert_eq!(result.dtype().identity(), dtype(brain).identity());
            assert_eq!(
                canonical(&result),
                canonical(&left.remainder(&narrow).unwrap()),
                "{divisor}"
            );

            let value = widen(&narrow).to_vec::<f32>().unwrap()[0];
            // The dividends are the half values the tensor holds, not the F32 literals.
            let held = widen(&left).to_vec::<f32>().unwrap();
            let expected: Vec<f32> = held
                .iter()
                .map(|dividend| model(*dividend, value, brain))
                .collect();
            assert_lanes(&result, &expected, "narrowed divisor");
        }
    }
}

#[test]
fn in_place_follows_the_floor_rule_and_keeps_the_half_at_the_limits() {
    for brain in [false, true] {
        let dividends: Vec<f32> = (1..400).map(|index| index as f32 * 0.37 - 60.0).collect();
        let left = half(&dividends, &[dividends.len()], brain);
        for divisor in [
            half(&vec![0.7; dividends.len()], &[dividends.len()], brain),
            half(&[0.7], &[1], brain),
            half(&[-0.7], &[], brain),
        ] {
            let mut target = left.clone();
            target.remainder_(&divisor).unwrap();
            assert_eq!(target.dtype().identity(), dtype(brain).identity());
            assert_eq!(
                canonical(&target),
                canonical(&left.remainder(&divisor).unwrap())
            );
            assert_eq!(
                canonical(&target),
                canonical(&staged(&left, &divisor, brain))
            );
        }

        // The limits and the classes: the same lanes as the out-of-place call.
        let (largest, tiny) = limits(brain);
        let edge = [
            largest, -largest, tiny, -tiny, 1.0, -0.0, 0.0, INFINITY, NAN, 5.5,
        ];
        let divisors = [tiny, 0.5, 2.0, -2.0, 0.0, 3.0, -0.0, 3.0, 1.0, -INFINITY];
        let left = half(&edge, &[edge.len()], brain);
        let right = half(&divisors, &[divisors.len()], brain);

        let mut target = left.clone();
        let alias = target.clone();
        target.remainder_(&right).unwrap();
        assert_eq!(
            canonical(&target),
            canonical(&left.remainder(&right).unwrap())
        );

        let wanted: Vec<f32> = edge
            .iter()
            .zip(&divisors)
            .map(|(&a, &b)| model(a, b, brain))
            .collect();
        assert_lanes(&target, &wanted, "edge lanes");
        assert_eq!(
            canonical(&alias),
            canonical(&left),
            "the alias keeps its snapshot"
        );
    }
}

#[test]
fn an_alias_and_a_saved_value_keep_the_generation_before_the_update() -> Result<(), TensorError> {
    for brain in [false, true] {
        let leaf = half(&[2.0, 5.0], &[2], brain).requires_grad(true)?;
        let mut live = leaf.mul(&half(&[1.0], &[], brain))?;
        let alias = live.clone();
        let factor = half(&[7.0, 11.0], &[2], brain).requires_grad(true)?;
        let product = live.mul(&factor)?;

        live.remainder_(&half(&[3.0, 3.0], &[2], brain))?;
        assert_lanes(&live, &[2.0, 2.0], "updated");
        assert_lanes(&alias, &[2.0, 5.0], "alias");

        product.sum()?.backward()?;
        assert_lanes(
            &factor.grad().expect("factor gradient"),
            &[2.0, 5.0],
            "factor",
        );
        assert_lanes(&leaf.grad().expect("leaf gradient"), &[7.0, 11.0], "leaf");
    }
    Ok(())
}

#[test]
fn a_tracked_leaf_is_refused_and_a_failed_update_keeps_the_gradient_state()
-> Result<(), TensorError> {
    for brain in [false, true] {
        let mut leaf = half(&[9.0, -20.0], &[2], brain).requires_grad(true)?;
        let source = half(&[4.0, 8.0], &[2], brain);
        let error = leaf.remainder_(&source).expect_err("a tracked leaf");
        assert_eq!(error.kind(), ErrorKind::Gradient);
        assert_lanes(&leaf, &[9.0, -20.0], "refused leaf");

        {
            let _guard = no_grad();
            leaf.remainder_(&source)?;
        }

        assert_lanes(&leaf, &[1.0, 4.0], "no_grad update");

        let base = half(&[1.0, 2.0], &[2], brain).requires_grad(true)?;
        let mut tracked = base.mul(&half(&[3.0], &[], brain))?;
        let wide = half(&[1.0; 6], &[3, 2], brain);

        assert_eq!(
            tracked.remainder_(&wide).expect_err("expansion").kind(),
            ErrorKind::Shape
        );

        tracked.sum()?.backward()?;
        assert_lanes(&base.grad().expect("base gradient"), &[3.0, 3.0], "base");
    }
    Ok(())
}

/// The dividend receives the seed and the divisor `-seed * floor_quotient`, each half rounded,
/// for signed, special and saturating seeds; an operand that did not request a gradient stays
/// without one.
#[test]
fn seeds_and_requested_slots_give_the_floor_quotient_gradient_in_the_operand_dtype()
-> Result<(), TensorError> {
    for brain in [false, true] {
        let (largest, _) = limits(brain);
        let quotients = [3.0f32, -4.0, 4.0];
        let seeds = [NAN, INFINITY, -INFINITY, largest, -largest, -0.0, 1.0, -2.5];

        for seed in seeds {
            for (track_left, track_right) in [(true, false), (false, true), (true, true)] {
                let left = half(&[7.0, -7.0, 9.0], &[3], brain).requires_grad(track_left)?;
                let right = half(&[2.0; 3], &[3], brain).requires_grad(track_right)?;
                let output = left.remainder(&right)?;

                output.backward_with(
                    BackwardOptions::new()
                        .with_seed(half(&[seed; 3], &[3], brain))
                        .with_retain(false),
                )?;

                let wanted_divisor: Vec<f32> = quotients
                    .iter()
                    .map(|quotient| model_product(-seed, *quotient, brain))
                    .collect();

                for (operand, tracked, expected) in [
                    (&left, track_left, vec![seed; 3]),
                    (&right, track_right, wanted_divisor),
                ] {
                    let Some(gradient) = operand.grad() else {
                        assert!(!tracked, "{seed}: a requested gradient is absent");
                        continue;
                    };
                    assert!(tracked, "{seed}: an unrequested gradient is present");
                    assert_eq!(gradient.shape(), [3]);
                    assert_eq!(gradient.dtype().identity(), dtype(brain).identity());
                    assert_lanes(&gradient, &expected, &format!("seed {seed}"));
                }
            }
        }
    }
    Ok(())
}

/// The half product `seed * quotient` of two exact values, rounded once to the half.
fn model_product(seed: f32, quotient: f32, brain: bool) -> f32 {
    let product = half(
        &[(f64::from(seed) * f64::from(quotient)) as f32],
        &[1],
        brain,
    );

    widen(&product).to_vec::<f32>().unwrap()[0]
}

/// A divisor broadcast over the result receives the seed-weighted sum over the broadcast
/// positions, in its own shape; the dividend broadcast likewise receives the seed sum.
#[test]
fn a_broadcast_divisor_sums_its_quotient_gradient_and_a_shared_leaf_accumulates_both_slots()
-> Result<(), TensorError> {
    for brain in [false, true] {
        let left = half(&[7.0, -7.0, 9.0], &[3], brain).requires_grad(true)?;
        let right = half(&[2.0], &[1], brain).requires_grad(true)?;
        let output = left.remainder(&right)?;
        output.backward_with(
            BackwardOptions::new()
                .with_seed(half(&[1.0; 3], &[3], brain))
                .with_retain(false),
        )?;

        assert_lanes(&left.grad().expect("dividend"), &[1.0; 3], "dividend");
        // floor(7/2) + floor(-7/2) + floor(9/2) = 3 - 4 + 4.
        assert_lanes(&right.grad().expect("divisor"), &[-3.0], "divisor");

        let shared = half(&[7.0, -9.0], &[2], brain).requires_grad(true)?;
        shared.remainder(&shared)?.sum()?.backward()?;
        // x % x: the dividend slot gives 1 and the divisor slot -floor(x / x) = -1.
        assert_lanes(&shared.grad().expect("shared"), &[0.0, 0.0], "shared");
    }
    Ok(())
}

/// A tracked rank-zero divisor of another dtype beside a dimensioned half takes the original
/// value in the derivative: the divisor cotangent divides by the divisor as given and returns in
/// its dtype, while the forward value narrows it to the half.
#[test]
fn a_tracked_rank_zero_wider_divisor_keeps_its_original_value_in_the_derivative()
-> Result<(), TensorError> {
    for brain in [false, true] {
        let dividends = [7.5f32, -2.0, 3.0, 2.0];
        let mut differing = 0;
        for original_divisor in [0.1f32, 0.3, 1.0 + 1.0 / 256.0, 2.3] {
            let left = half(&dividends, &[4], brain).requires_grad(true)?;
            let divisor = Tensor::scalar(original_divisor)?.requires_grad(true)?;
            let output = left.remainder(&divisor)?;
            assert_eq!(output.dtype().identity(), dtype(brain).identity());

            output.backward_with(
                BackwardOptions::new()
                    .with_seed(half(&[1.0; 4], &[4], brain))
                    .with_retain(false),
            )?;

            let gradient = divisor.grad().expect("divisor gradient");
            assert_eq!(gradient.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(gradient.shape(), Vec::<usize>::new());

            // The floor of the exact quotient (ATen's `div_floor` takes `fmod` first, so `3 / 0.1f32`,
            // whose F32 quotient rounds up to 30, floors to 29).
            let floors = |divisor: f32| -> f32 {
                dividends
                    .iter()
                    .map(|a| -((f64::from(*a) / f64::from(divisor)).floor() as f32))
                    .sum()
            };

            let original = floors(original_divisor);
            let narrowed = widen(&half(&[original_divisor], &[], brain))
                .to_vec::<f32>()
                .unwrap()[0];

            differing += usize::from(original != floors(narrowed));
            assert_eq!(
                gradient.to_vec::<f32>().unwrap(),
                [original],
                "brain={brain} divisor={original_divisor}"
            );
            assert_lanes(
                &left.grad().expect("dividend gradient"),
                &[1.0; 4],
                "dividend",
            );
        }

        // 0.1 separates the F16 classes; the midpoint 1 + 2^-8 (a BF16 tie that rounds to 1) the BF16 ones.
        assert!(differing > 0, "brain={brain}: no row separates the classes");
    }
    Ok(())
}
