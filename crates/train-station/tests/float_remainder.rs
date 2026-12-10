//! R03.03b04a: the functional floor `remainder` of F32 and F64 at the shape and class limits the
//! mixed-dtype tests of `float_quotient.rs` and the half tests leave out. The result is the
//! truncating `fmod` moved onto the divisor's side of zero. A result of rank nine (above the
//! inline rank of eight), the empty shapes and the refusal of an invalid broadcast are the shape
//! limits; an overflowing quotient, a quotient below the normal range, the zero and infinite
//! operands and NaN are the class limits. The dividend's gradient is the seed summed to the
//! dividend's shape and the divisor's is `-seed * floor_quotient` summed to the divisor's shape,
//! each in its operand's dtype; an empty result gives each operand a present zero of its own
//! shape, a leaf used by both operands accumulates both slots, and an operand that did not
//! request a gradient stays without one.

use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor, TensorError};

/// Rank nine, 12 elements each, 72 in the result.
const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

/// Operands of the validation fixture: fractional, exact, negative, signed-zero, zero-divisor and
/// infinite pairs meet across the size-one axes.
const CLASS_LEFT: [f64; 12] = [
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
const CLASS_RIGHT: [f64; 12] = [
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

/// Operands whose every quotient is exact, so that the floor quotient and each sum are exact in
/// either dtype and the gradient can be compared bit for bit.
const EXACT_LEFT: [f64; 12] = [
    7.5, -7.5, 2.25, -2.25, 0.5, -0.5, 100.0, -100.0, 3.0, -3.0, 9.0, -9.0,
];
const EXACT_RIGHT: [f64; 12] = [
    2.0, -2.0, 0.5, -0.25, 3.0, -3.0, 1.5, -1.5, 4.0, -4.0, 0.75, -0.75,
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

/// Quarter-valued seeds of mixed signs: every sum of them is exact in either dtype.
fn signed_seed(count: usize) -> Vec<f64> {
    (0..count).map(|i| (i % 7) as f64 * 0.25 - 0.5).collect()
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

            /// The floor remainder of c10: the truncating `fmod` plus the divisor when it is
            /// nonzero and on the other side of zero.
            fn floor_remainder(dividend: Float, divisor: Float) -> Float {
                let modulus = dividend % divisor;
                if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
                    modulus + divisor
                } else {
                    modulus
                }
            }

            /// The floor quotient of the pairs with an exact quotient, which is all this uses.
            fn exact_floor_quotient(dividend: Float, divisor: Float) -> Float {
                (dividend / divisor).floor()
            }

            fn same(actual: Float, expected: Float) -> bool {
                if expected.is_nan() {
                    actual.is_nan()
                } else {
                    actual.to_bits() == expected.to_bits()
                }
            }

            fn assert_same(actual: &Tensor, expected: &[Float], what: &str) {
                let actual = actual.to_vec::<Float>().unwrap();
                assert_eq!(actual.len(), expected.len(), "{what}");

                for (lane, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        same(*actual, *expected),
                        "{} {what} lane {lane}: {actual} vs {expected}",
                        $name
                    );
                }
            }

            /// A present positive zero of `shape` and this dtype.
            fn assert_present_zero(gradient: Option<Tensor>, shape: &[usize], what: &str) {
                let gradient = gradient.unwrap_or_else(|| panic!("{} {what}: no gradient", $name));
                assert_eq!(gradient.shape(), shape, "{} {what}", $name);

                let count = shape.iter().product::<usize>();
                assert_same(&gradient, &vec![0.0; count], what);
            }

            fn backward(out: &Tensor, seed: &[f64]) -> Result<(), TensorError> {
                out.backward_with(
                    BackwardOptions::new()
                        .with_seed(tensor(seed, out.shape())?)
                        .with_retain(false),
                )
            }

            fn rank_nine_expectation(left: &[f64], right: &[f64]) -> Vec<Float> {
                let (left, right) = (cast(left), cast(right));

                (0..72)
                    .map(|position| {
                        let dividend = left[source_index(position, &RESULT_SHAPE, &LEFT_SHAPE)];
                        let divisor = right[source_index(position, &RESULT_SHAPE, &RIGHT_SHAPE)];
                        floor_remainder(dividend, divisor)
                    })
                    .collect()
            }

            #[test]
            fn a_rank_nine_broadcast_gives_the_floor_remainder_and_the_summed_gradients()
            -> Result<(), TensorError> {
                let seed = signed_seed(72);
                let (left, right) = (cast(&EXACT_LEFT), cast(&EXACT_RIGHT));
                let mut dividend_sums = vec![0.0 as Float; 12];
                let mut divisor_sums = vec![0.0 as Float; 12];

                for (position, &seed) in cast(&seed).iter().enumerate() {
                    let first = source_index(position, &RESULT_SHAPE, &LEFT_SHAPE);
                    let second = source_index(position, &RESULT_SHAPE, &RIGHT_SHAPE);
                    dividend_sums[first] += seed;
                    divisor_sums[second] +=
                        -seed * exact_floor_quotient(left[first], right[second]);
                }

                let dividend = tensor(&EXACT_LEFT, &LEFT_SHAPE)?.requires_grad(true)?;
                let divisor = tensor(&EXACT_RIGHT, &RIGHT_SHAPE)?.requires_grad(true)?;
                let out = dividend.remainder(&divisor)?;

                assert_eq!(out.shape(), RESULT_SHAPE);
                assert_same(
                    &out,
                    &rank_nine_expectation(&EXACT_LEFT, &EXACT_RIGHT),
                    "rank nine",
                );

                backward(&out, &seed)?;
                let dividend_gradient = dividend.grad().expect("dividend gradient");
                let divisor_gradient = divisor.grad().expect("divisor gradient");

                assert_eq!(dividend_gradient.shape(), LEFT_SHAPE);
                assert_eq!(divisor_gradient.shape(), RIGHT_SHAPE);
                assert_same(&dividend_gradient, &dividend_sums, "rank nine dividend");
                assert_same(&divisor_gradient, &divisor_sums, "rank nine divisor");

                Ok(())
            }

            #[test]
            fn the_class_operands_broadcast_to_the_floor_remainder_and_the_dividend_gets_its_seed()
            -> Result<(), TensorError> {
                let seed = signed_seed(72);
                let mut dividend_sums = vec![0.0 as Float; 12];

                for (position, &seed) in cast(&seed).iter().enumerate() {
                    dividend_sums[source_index(position, &RESULT_SHAPE, &LEFT_SHAPE)] += seed;
                }

                let dividend = tensor(&CLASS_LEFT, &LEFT_SHAPE)?.requires_grad(true)?;
                let divisor = tensor(&CLASS_RIGHT, &RIGHT_SHAPE)?.requires_grad(true)?;

                let out = dividend.remainder(&divisor)?;
                assert_same(
                    &out,
                    &rank_nine_expectation(&CLASS_LEFT, &CLASS_RIGHT),
                    "class operands",
                );

                backward(&out, &seed)?;
                assert_same(
                    &dividend.grad().expect("dividend gradient"),
                    &dividend_sums,
                    "class dividend",
                );
                assert_eq!(
                    divisor.grad().expect("divisor gradient").shape(),
                    RIGHT_SHAPE
                );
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

                for (left, right, result) in shapes {
                    let count = |shape: &[usize]| shape.iter().product::<usize>();
                    let dividend = tensor(&values[..count(left)], left)?.requires_grad(true)?;
                    let divisor = tensor(&values[..count(right)], right)?.requires_grad(true)?;

                    let out = dividend.remainder(&divisor)?;
                    assert_eq!(out.shape(), result, "{left:?} % {right:?}");
                    assert!(out.to_vec::<Float>()?.is_empty());

                    out.sum()?.backward()?;
                    assert_present_zero(dividend.grad(), left, "empty dividend");
                    assert_present_zero(divisor.grad(), right, "empty divisor");
                }

                Ok(())
            }

            #[test]
            fn an_invalid_broadcast_is_refused_before_any_element_and_leaves_no_gradient()
            -> Result<(), TensorError> {
                let dividend = tensor(&[1.0, 2.0], &[2])?.requires_grad(true)?;
                let divisor = tensor(&[1.0, 2.0, 3.0], &[3])?.requires_grad(true)?;

                assert_eq!(
                    dividend.remainder(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );
                assert!(dividend.grad().is_none() && divisor.grad().is_none());

                // A zero-size axis against a size other than one is invalid too.
                let empty = tensor(&[], &[0])?;
                assert_eq!(
                    empty.remainder(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );

                Ok(())
            }

            #[test]
            fn overflow_underflow_and_the_ieee_classes_follow_the_floor_remainder()
            -> Result<(), TensorError> {
                let (max, tiny, normal) = (
                    Float::MAX as f64,
                    Float::from_bits(1) as f64,
                    Float::MIN_POSITIVE as f64,
                );
                let inf = Float::INFINITY;
                let nan = Float::NAN;
                let zero = 0.0 as Float;
                let negative_zero = -0.0 as Float;
                let run = |left: &[f64], right: &[f64]| -> Result<Tensor, TensorError> {
                    tensor(left, &[left.len()])?.remainder(&tensor(right, &[right.len()])?)
                };

                // A quotient beyond the finite range still has an exact `fmod`: an exact
                // multiple gives a zero that keeps the dividend's sign, and a quotient above
                // the mantissa range is exact too.
                let out = run(
                    &[max, -max, 0.5 * max, 1.0, -1.0, 6.0, max, -max, max, 1.0e10],
                    &[0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25, 1.0, 3.0],
                )?;
                assert_same(
                    &out,
                    &[
                        zero,
                        negative_zero,
                        zero,
                        zero,
                        negative_zero,
                        zero,
                        zero,
                        negative_zero,
                        zero,
                        1.0,
                    ],
                    "overflow",
                );

                // A remainder below the normal range keeps its value; a negative dividend
                // over a positive divisor moves up by the divisor (and rounds to it).
                let out = run(
                    &[normal, -normal, tiny, -tiny, 1.0, -1.0, normal, tiny, -tiny],
                    &[
                        2.0,
                        2.0,
                        2.0,
                        2.0,
                        Float::MAX as f64,
                        Float::MAX as f64,
                        -3.0,
                        tiny,
                        tiny,
                    ],
                )?;
                assert_same(
                    &out,
                    &[
                        Float::MIN_POSITIVE,
                        2.0,
                        Float::from_bits(1),
                        2.0,
                        1.0,
                        Float::MAX,
                        -3.0,
                        zero,
                        negative_zero,
                    ],
                    "underflow",
                );

                // `x % 0`, `inf % x`, NaN, `x % inf` of either sign, an exact multiple of zero.
                let out = run(
                    &[
                        0.0,
                        -0.0,
                        1.0,
                        -1.0,
                        f64::INFINITY,
                        -f64::INFINITY,
                        f64::INFINITY,
                        1.0,
                        -1.0,
                        0.0,
                        f64::NAN,
                        2.0,
                        5.5,
                        -5.5,
                        0.5,
                    ],
                    &[
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        0.0,
                        f64::NAN,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                        1.0,
                    ],
                )?;
                assert_same(
                    &out,
                    &[
                        nan, nan, nan, nan, nan, nan, nan, 1.0, inf, zero, nan, nan, -inf, inf, 0.5,
                    ],
                    "classes",
                );

                Ok(())
            }

            #[test]
            fn a_zero_divisor_gives_nan_and_the_divisor_gradient_of_the_ieee_quotient()
            -> Result<(), TensorError> {
                let dividend = tensor(&[1.0, -1.0, 0.0, 2.0], &[4])?.requires_grad(true)?;
                let divisor = tensor(&[0.0], &[1])?.requires_grad(true)?;

                let out = dividend.remainder(&divisor)?;
                assert_same(&out, &[Float::NAN; 4], "zero divisor");

                backward(&out, &[1.0, 1.0, 1.0, 0.5])?;
                assert_same(
                    &dividend.grad().expect("dividend gradient"),
                    &[1.0, 1.0, 1.0, 0.5],
                    "zero divisor dividend",
                );

                // The quotient `x / 0` is an infinity or NaN and the four products sum with NaN.
                assert_same(
                    &divisor.grad().expect("divisor gradient"),
                    &[Float::NAN],
                    "zero divisor divisor",
                );
                Ok(())
            }

            #[test]
            fn a_leaf_used_by_both_operands_accumulates_both_slots() -> Result<(), TensorError> {
                let values = [1.5, -2.0, 0.5, 3.0, -0.25, 1.25];

                // Two overlapping slices of one leaf make an interior element a dividend and a
                // divisor at once: the dividend slot adds one, the divisor slot `-floor(a / b)`
                // of the pair that divides by it. A view of an F64 leaf has no gradient yet (a
                // view of an F64 tracked tensor is refused as f32-only), so only F32 runs it.
                if std::mem::size_of::<Float>() == 4 {
                    let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                    let out = leaf
                        .slice(0, SliceRange::new(0, 5))?
                        .remainder(&leaf.slice(0, SliceRange::new(1, 6))?)?;

                    backward(&out, &[1.0; 5])?;
                    assert_same(
                        &leaf.grad().expect("leaf gradient"),
                        &[1.0, 2.0, 5.0, 1.0, 13.0, 1.0],
                        "shared leaf",
                    );
                }

                // The whole leaf as both operands: `x % x` is zero, the dividend slot adds the
                // seed and the divisor slot `-floor(x / x) = -1`, a present positive zero.
                let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                let out = leaf.remainder(&leaf)?;
                assert_same(
                    &out,
                    &[0.0, -0.0, 0.0, 0.0, -0.0, 0.0].map(|value| value as Float),
                    "x % x",
                );

                out.sum()?.backward()?;
                assert_present_zero(leaf.grad(), &[6], "leaf over itself");
                Ok(())
            }

            #[test]
            fn only_a_requested_operand_receives_a_gradient() -> Result<(), TensorError> {
                let plain = tensor(&[2.0, 4.0], &[2])?;
                let tracked = tensor(&[7.5, -7.5], &[2])?.requires_grad(true)?;

                tracked.remainder(&plain)?.sum()?.backward()?;
                assert_same(
                    &tracked.grad().expect("dividend only"),
                    &[1.0, 1.0],
                    "dividend only",
                );
                assert!(plain.grad().is_none());

                // `7.5 % 2 = 1.5` with the quotient 3, `-7.5 % 4 = 0.5` with the quotient -2.
                let tracked = tensor(&[2.0, 4.0], &[2])?.requires_grad(true)?;
                let plain = tensor(&[7.5, -7.5], &[2])?;
                plain.remainder(&tracked)?.sum()?.backward()?;
                assert_same(
                    &tracked.grad().expect("divisor only"),
                    &[-3.0, 2.0],
                    "divisor only",
                );
                assert!(plain.grad().is_none());

                // A rank-zero dividend against a divisor of shape `[1]`.
                let scalar = tensor(&[7.5], &[])?.requires_grad(true)?;
                let one = tensor(&[2.0], &[1])?.requires_grad(true)?;

                let out = scalar.remainder(&one)?;
                assert_eq!(out.shape(), [1]);
                assert_same(&out, &[1.5], "rank-zero dividend");

                out.sum()?.backward()?;
                let dividend_gradient = scalar.grad().expect("rank-zero dividend gradient");
                assert_eq!(dividend_gradient.shape(), []);
                assert_same(&dividend_gradient, &[1.0], "rank-zero dividend gradient");

                assert_same(
                    &one.grad().expect("size-one divisor gradient"),
                    &[-3.0],
                    "size-one",
                );
                Ok(())
            }
        }
    };
}

float_cases!(f32_cases, f32, "f32");
float_cases!(f64_cases, f64, "f64");
