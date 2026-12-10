//! R03.03b04g: the functional `div_floor` of F32 and F64 at the shape and class limits the
//! mixed-dtype tests of `float_quotient.rs` and the kernel tests of `ops/div_floor` leave out.
//! The quotient is ATen's `div_floor_floating` computed in the dtype (a zero divisor is the IEEE
//! `a / b`, otherwise the quotient is rebuilt from the rounded remainder, corrected for the
//! divisor's sign, a zero quotient keeps the sign of `a / b`, and the floor takes the 0.5
//! adjustment). A result of rank nine (above the inline rank of eight), the empty shapes and the
//! refusal of an invalid broadcast are the shape limits; overflow, a quotient below the normal
//! range, negative operands, ties, the zero and infinite operands and NaN are the class limits.
//! The derivative is a present positive zero for every requested float operand at that
//! operand's own shape and dtype, whatever the quotient or the seed (`div.Tensor_mode`): a
//! broadcast operand receives a zero of its own shape, an empty result still gives the divisor
//! of shape `[1]` a zero of shape `[1]`, and an operand that did not request a gradient stays
//! without one, for each of the three requested-slot subsets.

use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor, TensorError};

/// Rank nine, 12 elements each, 72 in the result.
const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

const LEFT: [f64; 12] = [
    7.5,
    -7.5,
    2.25,
    -2.25,
    0.0,
    -0.0,
    100.0,
    -100.0,
    3.0,
    -3.0,
    0.1,
    f64::INFINITY,
];
const RIGHT: [f64; 12] = [
    2.0,
    -2.0,
    0.5,
    0.0,
    -0.0,
    3.0,
    -0.25,
    1.0e-3,
    f64::INFINITY,
    f64::NEG_INFINITY,
    7.0,
    0.0,
];

/// The position in a row-major input of the same rank that a row-major result position reads,
/// a size-one axis repeating.
fn source_index(mut position: usize, result: &[usize], input: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;

    for axis in (0..result.len()).rev() {
        let coordinate = position % result[axis];
        position /= result[axis];
        if input[axis] != 1 {
            index += coordinate * stride;
        }
        stride *= input[axis];
    }

    index
}

/// Seeds over `count` elements: a mix of signs, every element NaN or infinite, and the largest
/// finite magnitudes that a gradient formula would overflow on.
fn seeds(count: usize, largest: f64) -> [Vec<f64>; 3] {
    let signed: Vec<f64> = (0..count).map(|i| (i % 7) as f64 * 0.25 - 0.6).collect();
    let special: Vec<f64> = (0..count)
        .map(|i| match i % 4 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            _ => -0.0,
        })
        .collect();
    let saturating: Vec<f64> = (0..count)
        .map(|i| if i % 2 == 0 { largest } else { -largest })
        .collect();

    [signed, special, saturating]
}

macro_rules! float_cases {
    ($module:ident, $float:ty, $name:literal) => {
        mod $module {
            use super::*;

            type Float = $float;

            fn cast(values: &[f64]) -> Vec<Float> {
                values.iter().map(|&value| value as Float).collect()
            }

            fn tensor(values: &[f64], shape: &[usize]) -> Result<Tensor, TensorError> {
                Tensor::from_slice(&cast(values))?.reshape(shape)
            }

            /// c10 `div_floor_floating`, written from the ATen sequence and independent of the
            /// library's lanes.
            fn floor_quotient(dividend: Float, divisor: Float) -> Float {
                if divisor == 0.0 {
                    return dividend / divisor;
                }

                let modulus = dividend % divisor;
                let mut quotient = (dividend - modulus) / divisor;
                if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
                    quotient -= 1.0;
                }

                if quotient == 0.0 {
                    return (0.0 as Float).copysign(dividend / divisor);
                }

                let mut floor = quotient.floor();
                if quotient - floor > 0.5 {
                    floor += 1.0;
                }

                floor
            }

            fn assert_same(actual: &Tensor, expected: &[Float], what: &str) {
                let actual = actual.to_vec::<Float>().unwrap();
                assert_eq!(actual.len(), expected.len(), "{} {what}", $name);

                for (lane, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    let same = if expected.is_nan() {
                        actual.is_nan()
                    } else {
                        actual.to_bits() == expected.to_bits()
                    };

                    assert!(same, "{} {what} lane {lane}: {actual} vs {expected}", $name);
                }
            }

            /// A present positive zero of `shape` and this dtype.
            fn assert_present_zero(gradient: Option<Tensor>, shape: &[usize], what: &str) {
                let gradient = gradient.unwrap_or_else(|| panic!("{} {what}: no gradient", $name));
                assert_eq!(gradient.shape(), shape, "{} {what}", $name);

                let count = shape.iter().product::<usize>();
                let zeros = vec![(0.0 as Float).to_bits(); count];
                let bits: Vec<_> = gradient
                    .to_vec::<Float>()
                    .unwrap()
                    .into_iter()
                    .map(Float::to_bits)
                    .collect();

                assert_eq!(bits, zeros, "{} {what}", $name);
            }

            /// The operands of `demand` (dividend 1, divisor 2) track a gradient.
            fn operands(
                (left, left_shape): (&[f64], &[usize]),
                (right, right_shape): (&[f64], &[usize]),
                demand: u8,
            ) -> Result<(Tensor, Tensor), TensorError> {
                let track = |tensor: Tensor, slot: u8| {
                    if demand & slot != 0 {
                        tensor.requires_grad(true)
                    } else {
                        Ok(tensor)
                    }
                };

                Ok((
                    track(tensor(left, left_shape)?, 1)?,
                    track(tensor(right, right_shape)?, 2)?,
                ))
            }

            /// Only the requested slots hold a present zero of their own shape.
            fn assert_demand(
                [(dividend, left_shape), (divisor, right_shape)]: [(&Tensor, &[usize]); 2],
                demand: u8,
                what: &str,
            ) {
                for (operand, shape, slot, side) in [
                    (dividend, left_shape, 1, "dividend"),
                    (divisor, right_shape, 2, "divisor"),
                ] {
                    if demand & slot != 0 {
                        assert_present_zero(operand.grad(), shape, &format!("{what} {side}"));
                    } else {
                        assert!(operand.grad().is_none(), "{} {what} {side}", $name);
                    }
                }
            }

            #[test]
            fn a_rank_nine_broadcast_floors_each_pair_and_gives_present_zero_gradients()
            -> Result<(), TensorError> {
                let (left, right) = (cast(&LEFT), cast(&RIGHT));
                let expected: Vec<Float> = (0..72)
                    .map(|position| {
                        floor_quotient(
                            left[source_index(position, &RESULT_SHAPE, &LEFT_SHAPE)],
                            right[source_index(position, &RESULT_SHAPE, &RIGHT_SHAPE)],
                        )
                    })
                    .collect();

                for demand in 1..=3 {
                    for seed in seeds(72, Float::MAX as f64) {
                        let (dividend, divisor) =
                            operands((&LEFT, &LEFT_SHAPE), (&RIGHT, &RIGHT_SHAPE), demand)?;

                        let out = dividend.div_floor(&divisor)?;
                        assert_eq!(out.shape(), RESULT_SHAPE);
                        assert_same(&out, &expected, "rank nine");

                        out.backward_with(BackwardOptions::new().with_seed(tensor(&seed, &RESULT_SHAPE)?).with_retain(false))?;
                        assert_demand(
                            [(&dividend, &LEFT_SHAPE), (&divisor, &RIGHT_SHAPE)],
                            demand,
                            "rank nine",
                        );
                    }
                }

                Ok(())
            }

            #[test]
            fn an_empty_result_keeps_each_operand_gradient_at_its_own_shape()
            -> Result<(), TensorError> {
                let shapes: [(&[usize], &[usize], &[usize]); 4] = [
                    (&[0], &[1], &[0]),
                    (&[2, 0], &[2, 1], &[2, 0]),
                    (&[0, 3], &[1, 3], &[0, 3]),
                    (&[], &[0, 2], &[0, 2]),
                ];
                let values = [7.5, -7.5, 0.0, 1.0, -0.0, 3.0];
                let count = |shape: &[usize]| shape.iter().product::<usize>();

                for (left, right, result) in shapes {
                    for demand in 1..=3 {
                        let (dividend, divisor) = operands(
                            (&values[..count(left)], left),
                            (&values[..count(right)], right),
                            demand,
                        )?;

                        let out = dividend.div_floor(&divisor)?;
                        assert_eq!(out.shape(), result, "{left:?} / {right:?}");
                        assert!(out.to_vec::<Float>()?.is_empty());

                        // The explicit typed seed of the empty result, as the process wire
                        // cannot carry an empty F64 seed.
                        out.backward_with(BackwardOptions::new().with_seed(tensor(&[], result)?).with_retain(false))?;

                        assert_demand([(&dividend, left), (&divisor, right)], demand, "empty");
                    }
                }

                Ok(())
            }

            #[test]
            fn an_invalid_broadcast_is_refused_before_any_element_and_leaves_no_gradient()
            -> Result<(), TensorError> {
                let dividend = tensor(&[1.0, 2.0], &[2])?.requires_grad(true)?;
                let divisor = tensor(&[1.0, 2.0, 3.0], &[3])?.requires_grad(true)?;

                assert_eq!(
                    dividend.div_floor(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );
                assert!(dividend.grad().is_none() && divisor.grad().is_none());

                // A zero-size axis against a size other than one is invalid too.
                let empty = tensor(&[], &[0])?;
                assert_eq!(
                    empty.div_floor(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );

                // A valid call right after the refusals still answers.
                let out = dividend.div_floor(&tensor(&[0.5, -2.0], &[2])?)?;
                assert_same(&out, &[2.0, -1.0], "recovery");

                Ok(())
            }

            #[test]
            fn negative_operands_and_ties_floor_toward_negative_infinity() -> Result<(), TensorError> {
                let run = |left: &[f64], right: &[f64]| -> Result<Tensor, TensorError> {
                    tensor(left, &[left.len()])?.div_floor(&tensor(right, &[right.len()])?)
                };

                // Signs of both operands; exact multiples; halves, which a one-rounding
                // `floor(a / b)` and ATen agree on here.
                let out = run(
                    &[7.0, -7.0, 7.0, -7.0, 7.5, -7.5, 6.0, -6.0, 0.5, -0.5, 1.5, -1.5, 2.5],
                    &[2.0, 2.0, -2.0, -2.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                )?;
                let expected: [Float; 13] =
                    [3.0, -4.0, -4.0, 3.0, 3.0, -4.0, 2.0, -2.0, 0.0, -1.0, 1.0, -2.0, 2.0];
                assert_same(&out, &expected, "floor rounding");

                // ATen rebuilds the quotient from the remainder: `6 / 0.3` rounds to 20 in F32
                // but its floor quotient is 19 (the remainder is 0.29999977).
                if std::mem::size_of::<Float>() == 4 {
                    assert_same(&run(&[6.0], &[0.3])?, &[19.0], "rebuilt quotient");
                }

                Ok(())
            }

            #[test]
            fn overflow_underflow_and_the_ieee_classes_follow_the_floor_sequence()
            -> Result<(), TensorError> {
                let (max, tiny, normal) = (
                    Float::MAX as f64,
                    Float::from_bits(1) as f64,
                    Float::MIN_POSITIVE as f64,
                );
                let inf = Float::INFINITY;
                let (zero, negative_zero, nan) = (0.0 as Float, -0.0 as Float, Float::NAN);
                let run = |left: &[f64], right: &[f64]| -> Result<Tensor, TensorError> {
                    tensor(left, &[left.len()])?.div_floor(&tensor(right, &[right.len()])?)
                };

                // An overflowing quotient stays a signed infinity (a divisor below the normal
                // range included); a quotient above the mantissa range is its own floor.
                let out = run(
                    &[max, -max, 0.5 * max, 1.0, -1.0, 6.0, max, -max, max],
                    &[0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25, 1.0],
                )?;
                assert_same(
                    &out,
                    &[inf, -inf, inf, inf, -inf, 2.0, -inf, inf, Float::MAX],
                    "overflow",
                );

                // A positive quotient below one is a positive zero; a negative one floors to
                // -1 (the zero keeps its sign only when the pair has no remainder to correct).
                let out = run(
                    &[normal, -normal, tiny, -tiny, 1.0, -1.0, normal, 0.9, -0.9],
                    &[2.0, 2.0, 2.0, 2.0, max, max, -3.0, 1.0, 1.0],
                )?;
                assert_same(
                    &out,
                    &[zero, -1.0, zero, -1.0, zero, -1.0, -1.0, zero, -1.0],
                    "underflow",
                );

                // An exact multiple that rounds to a zero quotient keeps the sign of `a / b`.
                let out = run(&[0.0, -0.0, 0.0, -0.0], &[3.0, 3.0, -3.0, -3.0])?;
                assert_same(&out, &[zero, negative_zero, negative_zero, zero], "zero dividend");

                // `0 / 0`, `x / 0`, `inf / inf`, `x / inf` and NaN: no error, the IEEE class.
                let out = run(
                    &[
                        0.0,
                        -0.0,
                        1.0,
                        -1.0,
                        f64::INFINITY,
                        -f64::INFINITY,
                        1.0,
                        -1.0,
                        f64::NAN,
                        5.5,
                    ],
                    &[
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::INFINITY,
                        0.0,
                        f64::NEG_INFINITY,
                    ],
                )?;
                assert_same(
                    &out,
                    &[nan, nan, inf, inf, nan, nan, zero, -1.0, nan, -1.0],
                    "classes",
                );

                Ok(())
            }

            #[test]
            fn a_leaf_used_by_both_operands_accumulates_present_zeros_into_its_own_shape()
            -> Result<(), TensorError> {
                let values = [1.5, -2.0, 0.5, 3.0, -0.25, 1.25];

                // Two overlapping slices of one leaf make an interior element a dividend and a
                // divisor at once. A view of an F64 leaf has no gradient yet (a view of an F64
                // tracked tensor is refused as f32-only), so only F32 runs it.
                if std::mem::size_of::<Float>() == 4 {
                    for seed in seeds(5, Float::MAX as f64) {
                        let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                        let out = leaf
                            .slice(0, SliceRange::new(0, 5))?
                            .div_floor(&leaf.slice(0, SliceRange::new(1, 6))?)?;

                        out.backward_with(BackwardOptions::new().with_seed(tensor(&seed, &[5])?).with_retain(false))?;
                        assert_present_zero(leaf.grad(), &[6], "shared leaf");
                    }
                }

                // The whole leaf as both operands.
                let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                leaf.div_floor(&leaf)?.sum()?.backward()?;
                assert_present_zero(leaf.grad(), &[6], "leaf over itself");

                Ok(())
            }

            #[test]
            fn a_broadcast_scalar_operand_receives_a_zero_of_its_own_shape() -> Result<(), TensorError> {
                // A broadcast divisor of shape `[1]` and a rank-zero dividend.
                let scalar = tensor(&[7.5], &[])?.requires_grad(true)?;
                let one = tensor(&[0.0], &[1])?.requires_grad(true)?;

                let out = scalar.div_floor(&one)?;
                assert_eq!(out.shape(), [1]);
                out.sum()?.backward()?;
                assert_present_zero(scalar.grad(), &[], "rank-zero dividend");
                assert_present_zero(one.grad(), &[1], "size-one divisor");

                Ok(())
            }
        }
    };
}

float_cases!(f32_cases, f32, "f32");
float_cases!(f64_cases, f64, "f64");
