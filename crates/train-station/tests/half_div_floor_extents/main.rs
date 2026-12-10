//! R03.03b04ga: F16 and BF16 `div_floor` at the shape, class and gradient limits the tier, layout
//! and consumer tests of `half_div_floor.rs` leave out. ATen floors a half quotient in one of two
//! ways selected by the divisor's layout: a single-element divisor computes the F32 floor
//! quotient of both operands and narrows once, any other divisor floors with every step rounding
//! to the half. Here are a result of rank nine, the empty shapes at every gradient demand, the
//! refusal of an invalid broadcast, overflow, subnormal and signed-zero quotients, zero, infinite
//! and NaN operands under both classes, the present-zero gradient under signed, special and
//! saturating seeds with requested slots, and (in `schedules`) every forced kernel tier built
//! inside the forcing runtime and the bitwise equality of one and four workers. The models in
//! `common` restate the c10 body; the quotient is floored, not truncated.
#![allow(clippy::min_ident_chars)]
mod common;
mod schedules;

use train_station::{BackwardOptions, Bf16, ErrorKind, F16, TensorError};

use common::{
    INFINITY, canonical, canonical_values, dtype, expanded, general_values, half, narrow,
    single_values,
};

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

/// The values rounded to the half, as the operands of a tensor hold them.
fn rounded(values: &[f32], brain: bool) -> Vec<f32> {
    values.iter().map(|&value| narrow(value, brain)).collect()
}

#[test]
fn a_rank_nine_result_matches_the_models_in_both_classes() {
    let left = [
        7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INFINITY,
    ];
    let right = [
        2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INFINITY, -INFINITY, 7.0, 0.0,
    ];

    for brain in [false, true] {
        let (left, right) = (rounded(&left, brain), rounded(&right, brain));
        let dividend = half(&left, &LEFT_SHAPE, brain);
        let divisor = half(&right, &RIGHT_SHAPE, brain);

        let result = dividend.div_floor(&divisor).unwrap();
        assert_eq!(result.shape(), RESULT_SHAPE);
        assert_eq!(result.dtype().identity(), dtype(brain).identity());

        let wanted = general_values(
            &expanded(&left, &LEFT_SHAPE, &RESULT_SHAPE),
            &expanded(&right, &RIGHT_SHAPE, &RESULT_SHAPE),
            brain,
        );
        assert_eq!(canonical(&result), canonical_values(&wanted));

        // A divisor of one element at rank nine takes the other class.
        let one = half(&[3.0], &[1; 9], brain);
        let result = dividend.div_floor(&one).unwrap();
        assert_eq!(result.shape(), LEFT_SHAPE);
        assert_eq!(
            canonical(&result),
            canonical_values(&single_values(&left, 3.0, brain))
        );
    }
}

/// The result of an empty shape is empty at every demand, and each requested operand gets a
/// present zero of its own shape and dtype.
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
            for (track_left, track_right) in [(true, false), (false, true), (true, true)] {
                let count = |shape: &[usize]| shape.iter().product::<usize>();
                let left = half(&vec![7.5; count(left_shape)], left_shape, brain)
                    .requires_grad(track_left)
                    .unwrap();
                let right = half(&vec![0.5; count(right_shape)], right_shape, brain)
                    .requires_grad(track_right)
                    .unwrap();

                let result = left.div_floor(&right).unwrap();
                assert_eq!(result.shape(), result_shape, "{left_shape:?}");
                assert_eq!(result.dtype().identity(), dtype(brain).identity());
                assert!(canonical(&result).is_empty());

                result.sum().unwrap().backward().unwrap();

                for (operand, tracked, shape) in [
                    (&left, track_left, left_shape),
                    (&right, track_right, right_shape),
                ] {
                    let Some(gradient) = operand.grad() else {
                        assert!(!tracked, "{left_shape:?}: a requested gradient is absent");
                        continue;
                    };
                    assert!(
                        tracked,
                        "{left_shape:?}: an unrequested gradient is present"
                    );
                    assert_eq!(gradient.shape(), shape, "{left_shape:?}");
                    assert_eq!(gradient.dtype().identity(), dtype(brain).identity());
                    assert!(canonical(&gradient).iter().all(|bits| *bits == 0));
                }
            }
        }
    }
}

#[test]
fn an_invalid_broadcast_is_a_shape_error_and_in_place_keeps_the_target() {
    for brain in [false, true] {
        let left = half(&[1.0, 2.0], &[2], brain);
        let right = half(&[1.0, 2.0, 3.0], &[3], brain);
        let error = left.div_floor(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);

        let mut target = left.clone();
        let error = target.div_floor_(&right).expect_err("an invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert_eq!(canonical(&target), canonical(&left));

        // The error leaves nothing behind: a valid call recovers.
        let valid = half(&[2.0, 4.0], &[2], brain);
        assert_eq!(
            canonical(&left.div_floor(&valid).unwrap()),
            canonical_values(&[0.0, 0.0])
        );
    }
}

/// Quotients beyond the finite range are a signed infinity, a small quotient floors to a zero of
/// the quotient's sign when positive and to -1 when negative (where truncation gives a negative
/// zero), and `0 / 0`, `x / 0` and NaN are the IEEE results: in both classes (the single-element
/// class is one rank-zero divisor per lane).
#[test]
fn overflow_underflow_signed_zero_and_zero_divisors_follow_the_models_in_both_classes() {
    for brain in [false, true] {
        let (largest, tiny) = limits(brain);
        let normal = if brain {
            2.0f32.powi(-126)
        } else {
            2.0f32.powi(-14)
        };

        let dividends = [
            largest,
            -largest,
            tiny,
            -tiny,
            1.0,
            -1.0,
            normal,
            -normal,
            -0.0,
            0.0,
            1.0,
            -1.0,
            0.0,
            f32::NAN,
            INFINITY,
            1.0,
        ];
        let divisors = [
            0.5, 0.5, 2.0, 2.0, tiny, tiny, -3.0, 3.0, 3.0, -3.0, 0.0, -0.0, 0.0, 1.0, 2.0,
            INFINITY,
        ];

        let left = half(&dividends, &[dividends.len()], brain);
        let vector = half(&divisors, &[divisors.len()], brain);

        assert_eq!(
            canonical(&left.div_floor(&vector).unwrap()),
            canonical_values(&general_values(&dividends, &divisors, brain)),
            "general"
        );

        for (lane, divisor) in divisors.iter().enumerate() {
            let scalar = half(&[*divisor], &[], brain);
            let result = left.div_floor(&scalar).unwrap();
            let wanted = single_values(&dividends, *divisor, brain);
            assert_eq!(
                canonical(&result)[lane],
                canonical_values(&wanted)[lane],
                "single lane {lane}"
            );
        }

        let floor = |index: usize| canonical(&left.div_floor(&vector).unwrap())[index];
        let value = |number: f32| canonical_values(&[number])[0];
        // Floors worked by hand: a negative tiny quotient is -1, not a negative zero.
        assert_eq!(floor(0), value(INFINITY));
        assert_eq!(floor(1), value(-INFINITY));
        assert_eq!(floor(2), value(0.0));
        assert_eq!(floor(3), value(-1.0));
        assert_eq!(floor(5), value(-INFINITY));
        assert_eq!(floor(6), value(-1.0));
        assert_eq!(floor(7), value(-1.0));
        assert_eq!(floor(8), value(-0.0));
        assert_eq!(floor(9), value(-0.0));
        assert_eq!(floor(10), value(INFINITY));
        assert_eq!(floor(11), value(INFINITY));
        assert_eq!(floor(12), value(f32::NAN));
        assert_eq!(floor(14), value(f32::NAN));
        assert_eq!(floor(15), value(0.0));
    }
}

/// A divisor of one element and a divisor vector of the same value floor in the class their layout
/// selects, and the classes differ where the half rounding of the per-step body crosses an
/// integer: BF16 -1744 / 3 is -580 per step (a multiple of four) but -584 narrowed once from the
/// F32 floor -582.
#[test]
fn the_classes_differ_where_half_rounding_crosses_an_integer() {
    let dividends = [
        -1744.0f32, 1744.0, -3001.0, 3001.0, -8872.0, 18832.0, -513.0, 259.0,
    ];

    for brain in [false, true] {
        let dividends = rounded(&dividends, brain);
        let left = half(&dividends, &[dividends.len()], brain);
        let vector = half(&vec![3.0; dividends.len()], &[dividends.len()], brain);
        let one = half(&[3.0], &[1], brain);

        let (by_vector, by_one) = (
            canonical(&left.div_floor(&vector).unwrap()),
            canonical(&left.div_floor(&one).unwrap()),
        );

        assert_eq!(
            by_vector,
            canonical_values(&general_values(
                &dividends,
                &vec![3.0; dividends.len()],
                brain
            ))
        );
        assert_eq!(
            by_one,
            canonical_values(&single_values(&dividends, 3.0, brain))
        );

        if brain {
            assert_ne!(by_vector, by_one, "the classes must differ somewhere");
            assert_eq!(by_vector[0], canonical_values(&[-580.0])[0]);
            assert_eq!(by_one[0], canonical_values(&[-584.0])[0]);
        }
    }
}

/// Every seed, including NaN, infinities and the saturating largest finite value, gives each
/// requested operand a present positive zero of its own shape and dtype (the floor is not
/// differentiated), and an operand that did not request a gradient stays without one; a leaf used
/// for both operands accumulates both.
#[test]
fn seeds_and_requested_slots_give_present_zeros_in_the_operand_dtype() -> Result<(), TensorError> {
    for brain in [false, true] {
        let (largest, _) = limits(brain);
        let seeds = [f32::NAN, INFINITY, -INFINITY, largest, -largest, -0.0, 1.0];

        for seed in seeds {
            for (track_left, track_right) in [(true, false), (false, true), (true, true)] {
                let left = half(&[7.0, -7.0, 9.0], &[3], brain).requires_grad(track_left)?;
                let right = half(&[2.0], &[1], brain).requires_grad(track_right)?;

                let output = left.div_floor(&right)?;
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
        shared.div_floor(&shared)?.sum()?.backward()?;

        assert_eq!(
            canonical(&shared.grad().expect("shared gradient")),
            canonical_values(&[0.0, 0.0]),
            "shared"
        );
    }
    Ok(())
}

/// A tracked result keeps its history through a floor quotient of a broadcast divisor, and the
/// gradient of a saturating seed does not leak into the operand dtype's range.
#[test]
fn a_broadcast_divisor_gradient_is_a_zero_of_the_divisors_own_shape() -> Result<(), TensorError> {
    for brain in [false, true] {
        let (largest, _) = limits(brain);
        let left = half(&[1.0; 6], &[3, 2], brain).requires_grad(true)?;
        let right = half(&[0.5, -0.5], &[2], brain).requires_grad(true)?;

        left.div_floor(&right)?.backward_with(
            BackwardOptions::new()
                .with_seed(half(&[largest; 6], &[3, 2], brain))
                .with_retain(false),
        )?;

        for (operand, shape) in [(&left, &[3, 2][..]), (&right, &[2][..])] {
            let gradient = operand.grad().expect("a present gradient");
            assert_eq!(gradient.shape(), shape);
            assert_eq!(gradient.dtype().identity(), dtype(brain).identity());
            assert!(canonical(&gradient).iter().all(|bits| *bits == 0));
        }
    }
    Ok(())
}

/// The in-place floor quotient overflows to a signed infinity and floors a negative lane down.
#[test]
fn in_place_overflows_to_infinity_and_floors_negative_lanes_down() {
    for brain in [false, true] {
        let (largest, _) = limits(brain);
        let mut target = half(&[largest, -largest, 1.0, -1.0], &[4], brain);
        target.div_floor_(&half(&[0.5], &[1], brain)).unwrap();
        assert_eq!(
            canonical(&target),
            canonical_values(&[INFINITY, -INFINITY, 2.0, -2.0])
        );

        let mut target = half(&[-7.0, 7.0, -0.5], &[3], brain);
        target.div_floor_(&half(&[2.0], &[], brain)).unwrap();
        assert_eq!(canonical(&target), canonical_values(&[-4.0, 3.0, -1.0]));
        assert_eq!(target.dtype().identity(), dtype(brain).identity());
    }
}
