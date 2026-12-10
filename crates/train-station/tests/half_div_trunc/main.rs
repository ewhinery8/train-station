//! R03.03b03c: F16 and BF16 `div_trunc` and `div_trunc_` at the shape, class, state and schedule
//! limits the tier, layout and gradient tests of `half_execution/` and
//! `half_dtypes/` leave out. ATen truncates a half quotient in one of two ways selected by
//! the divisor's layout: a single-element divisor computes `narrow(trunc(f32 a / f32 b))`, any
//! other divisor `trunc(narrow(f32 a / f32 b))`. Here are a result of rank nine, the empty shapes,
//! the refusal of an invalid broadcast, overflow, subnormal and signed-zero quotients, zero,
//! infinite and NaN operands under both classes, the in-place class, overflow, alias, generation
//! and failure state, the present-zero gradient under signed, special and saturating seeds with
//! requested slots, and the bitwise equality of one and four workers. The derivative is a present
//! positive zero of each requested operand's own shape and dtype, whatever the quotient or the
//! seed.
#![allow(clippy::min_ident_chars)]
mod common;
mod schedules;

use train_station::{BackwardOptions, Bf16, ErrorKind, F16, Tensor, TensorError, no_grad};

use common::{INFINITY, canonical, dtype, general, half, single};

const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

/// The largest finite and the smallest positive subnormal value of the half.
fn limits(brain: bool) -> (f32, f32) {
    if brain {
        (Bf16(0x7f7f).to_f32(), Bf16(1).to_f32())
    } else {
        (F16(0x7bff).to_f32(), F16(1).to_f32())
    }
}

fn assert_lanes(actual: &Tensor, expected: &[f32], label: &str) {
    let wanted: Vec<u32> = expected
        .iter()
        .map(|value| {
            if value.is_nan() {
                f32::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect();

    assert_eq!(canonical(actual), wanted, "{label}");
}

#[test]
fn a_rank_nine_result_matches_the_staged_oracle_in_both_classes() {
    let left = [
        7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INFINITY,
    ];
    let right = [
        2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INFINITY, -INFINITY, 7.0, 0.0,
    ];

    for brain in [false, true] {
        let dividend = half(&left, &LEFT_SHAPE, brain);
        let divisor = half(&right, &RIGHT_SHAPE, brain);

        let result = dividend.div_trunc(&divisor).unwrap();
        assert_eq!(result.shape(), RESULT_SHAPE);
        assert_eq!(result.dtype().identity(), dtype(brain).identity());
        assert_eq!(
            canonical(&result),
            canonical(&general(&dividend, &divisor, brain))
        );

        // A divisor of one element at rank nine takes the other class.
        let one = half(&[3.0], &[1; 9], brain);
        let result = dividend.div_trunc(&one).unwrap();
        assert_eq!(result.shape(), LEFT_SHAPE);
        assert_eq!(
            canonical(&result),
            canonical(&single(&dividend, &one, brain))
        );
    }
}

#[test]
fn the_empty_shapes_give_an_empty_result_and_shaped_zero_gradients() {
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

            let result = left.div_trunc(&right).unwrap();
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
        let error = left.div_trunc(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);

        let mut target = left.clone();
        let error = target.div_trunc_(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert_eq!(canonical(&target), canonical(&left));
    }
}

/// Quotients beyond the finite range are a signed infinity, a quotient below the smallest
/// subnormal is a zero of the quotient's sign, and `0 / 0`, `x / 0` and NaN are the IEEE results:
/// in both classes (the single-element class is one rank-zero divisor per lane).
#[test]
fn overflow_underflow_signed_zero_and_zero_divisors_follow_ieee_in_both_classes() {
    for brain in [false, true] {
        let (largest, tiny) = limits(brain);
        let dividends = [
            largest,
            -largest,
            tiny,
            -tiny,
            1.0,
            -0.0,
            0.0,
            1.0,
            -1.0,
            f32::NAN,
        ];
        let divisors = [0.5, 0.5, 2.0, 2.0, tiny, 3.0, 0.0, -0.0, 0.0, 1.0];
        let expected = [
            INFINITY,
            -INFINITY,
            0.0,
            -0.0,
            INFINITY,
            -0.0,
            f32::NAN,
            -INFINITY,
            -INFINITY,
            f32::NAN,
        ];

        let left = half(&dividends, &[dividends.len()], brain);
        let vector = half(&divisors, &[divisors.len()], brain);
        assert_lanes(&left.div_trunc(&vector).unwrap(), &expected, "general");

        for (lane, divisor) in divisors.iter().enumerate() {
            let scalar = half(&[*divisor], &[], brain);
            let result = left.div_trunc(&scalar).unwrap();

            // The F32 quotient truncates first; the conversion to the half then overflows.
            let want = (dividends[lane] / *divisor).trunc();
            assert_eq!(
                canonical(&result)[lane],
                canonical(&half(&[want], &[1], brain))[0],
                "single lane {lane}"
            );
        }
    }
}

#[test]
fn in_place_follows_the_divisor_class_and_overflows_to_infinity() {
    for brain in [false, true] {
        let dividends: Vec<f32> = (1..400).map(|index| index as f32 * 0.37 - 60.0).collect();
        let left = half(&dividends, &[dividends.len()], brain);
        let vector = half(&vec![0.7; dividends.len()], &[dividends.len()], brain);
        let one = half(&[0.7], &[1], brain);
        let (by_vector, by_one) = (general(&left, &vector, brain), single(&left, &one, brain));

        assert_ne!(
            canonical(&by_vector),
            canonical(&by_one),
            "the classes must differ somewhere"
        );

        let mut target = left.clone();
        target.div_trunc_(&vector).unwrap();
        assert_eq!(canonical(&target), canonical(&by_vector));

        let mut target = left.clone();
        target.div_trunc_(&one).unwrap();
        assert_eq!(canonical(&target), canonical(&by_one));
        assert_eq!(target.dtype().identity(), dtype(brain).identity());

        let (largest, _) = limits(brain);
        let mut target = half(&[largest, -largest, 1.0], &[3], brain);
        target.div_trunc_(&half(&[0.5], &[1], brain)).unwrap();
        assert_lanes(&target, &[INFINITY, -INFINITY, 2.0], "overflow");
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

        live.div_trunc_(&half(&[100.0, 100.0], &[2], brain))?;
        assert_lanes(&live, &[0.0, 0.0], "updated");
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
        let mut leaf = half(&[9.0, 20.0], &[2], brain).requires_grad(true)?;
        let source = half(&[4.0, 8.0], &[2], brain);

        let error = leaf.div_trunc_(&source).expect_err("a tracked leaf");
        assert_eq!(error.kind(), ErrorKind::Gradient);
        assert_lanes(&leaf, &[9.0, 20.0], "refused leaf");

        {
            let _guard = no_grad();
            leaf.div_trunc_(&source)?;
        }

        assert_lanes(&leaf, &[2.0, 2.0], "no_grad update");

        let base = half(&[1.0, 2.0], &[2], brain).requires_grad(true)?;
        let mut tracked = base.mul(&half(&[3.0], &[], brain))?;
        let wide = half(&[1.0; 6], &[3, 2], brain);

        assert_eq!(
            tracked.div_trunc_(&wide).expect_err("expansion").kind(),
            ErrorKind::Shape
        );

        tracked.sum()?.backward()?;
        assert_lanes(&base.grad().expect("base gradient"), &[3.0, 3.0], "base");
    }
    Ok(())
}

/// Every seed, including NaN, infinities and the saturating largest finite value, gives each
/// requested operand a present positive zero of its own shape and dtype, and an operand that did
/// not request a gradient stays without one; a leaf used for both operands accumulates both.
#[test]
fn seeds_and_requested_slots_give_present_zeros_in_the_operand_dtype() -> Result<(), TensorError> {
    for brain in [false, true] {
        let (largest, _) = limits(brain);
        let seeds = [f32::NAN, INFINITY, -INFINITY, largest, -largest, -0.0, 1.0];

        for seed in seeds {
            for (track_left, track_right) in [(true, false), (false, true), (true, true)] {
                let left = half(&[7.0, -7.0, 9.0], &[3], brain).requires_grad(track_left)?;
                let right = half(&[2.0], &[1], brain).requires_grad(track_right)?;

                let output = left.div_trunc(&right)?;
                output.backward_with(
                    BackwardOptions::new()
                        .with_seed(half(&[seed; 3], &[3], brain))
                        .with_retain(false),
                )?;

                for (operand, tracked, shape) in [
                    (&left, track_left, &[3][..]),
                    (&right, track_right, &[1][..]),
                ] {
                    let Some(gradient) = operand.grad() else {
                        assert!(!tracked, "{seed}: a requested gradient is absent");
                        continue;
                    };
                    assert!(tracked, "{seed}: an unrequested gradient is present");
                    assert_eq!(gradient.shape(), shape);
                    assert_eq!(gradient.dtype().identity(), dtype(brain).identity());
                    assert!(canonical(&gradient).iter().all(|bits| *bits == 0), "{seed}");
                }
            }
        }

        let shared = half(&[7.0, -9.0], &[2], brain).requires_grad(true)?;
        shared.div_trunc(&shared)?.sum()?.backward()?;

        assert_lanes(
            &shared.grad().expect("shared gradient"),
            &[0.0, 0.0],
            "shared",
        );
    }
    Ok(())
}
