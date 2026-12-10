//! R03.03b03a: the functional `div_trunc` of F32 and F64 at the shape and class limits the
//! mixed-dtype tests of `float_quotient.rs` leave out. The quotient is `trunc(a / b)` computed in
//! the dtype. A result of rank nine (above the inline rank of eight), the empty shapes and the
//! refusal of an invalid broadcast are the shape limits; overflow, a quotient below the normal
//! range, the zero and infinite operands and NaN are the class limits. The derivative is a
//! present positive zero for every requested float operand at that operand's own shape and
//! dtype, whatever the quotient or the seed (d06a to d06e): a broadcast operand receives a zero
//! of its own shape, an empty result still gives the divisor of shape `[1]` a zero of shape
//! `[1]`, a leaf used by both operands accumulates both slots, and an operand that did not
//! request a gradient stays without one.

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

/// A seed of a mix of signs and nonfinite values over `count` elements, and the same seed
/// with every element NaN or infinite.
fn seeds(count: usize) -> [Vec<f64>; 2] {
    let signed: Vec<f64> = (0..count).map(|i| (i % 7) as f64 * 0.25 - 0.6).collect();
    let special: Vec<f64> = (0..count)
        .map(|i| match i % 4 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            _ => -0.0,
        })
        .collect();

    [signed, special]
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

            fn bits(tensor: &Tensor) -> Result<Vec<Vec<u8>>, TensorError> {
                Ok(tensor
                    .to_vec::<Float>()?
                    .into_iter()
                    .map(|value| value.to_le_bytes().to_vec())
                    .collect())
            }

            fn assert_same(actual: &Tensor, expected: &[Float], what: &str) {
                let actual = actual.to_vec::<Float>().unwrap();
                assert_eq!(actual.len(), expected.len(), "{what}");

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
                let zero = (0.0 as Float).to_le_bytes().to_vec();
                assert_eq!(bits(&gradient).unwrap(), vec![zero; count], "{what}");
            }

            #[test]
            fn a_rank_nine_broadcast_truncates_each_pair_and_gives_present_zero_gradients()
            -> Result<(), TensorError> {
                let (left, right) = (cast(&LEFT), cast(&RIGHT));
                let expected: Vec<Float> = (0..72)
                    .map(|position| {
                        let dividend = left[source_index(position, &RESULT_SHAPE, &LEFT_SHAPE)];
                        let divisor = right[source_index(position, &RESULT_SHAPE, &RIGHT_SHAPE)];
                        (dividend / divisor).trunc()
                    })
                    .collect();

                for seed in seeds(72) {
                    let dividend = tensor(&LEFT, &LEFT_SHAPE)?.requires_grad(true)?;
                    let divisor = tensor(&RIGHT, &RIGHT_SHAPE)?.requires_grad(true)?;

                    let out = dividend.div_trunc(&divisor)?;
                    assert_eq!(out.shape(), RESULT_SHAPE);
                    assert_same(&out, &expected, "rank nine");

                    out.backward_with(
                        BackwardOptions::new()
                            .with_seed(tensor(&seed, &RESULT_SHAPE)?)
                            .with_retain(false),
                    )?;

                    assert_present_zero(dividend.grad(), &LEFT_SHAPE, "rank nine dividend");
                    assert_present_zero(divisor.grad(), &RIGHT_SHAPE, "rank nine divisor");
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

                for (left, right, result) in shapes {
                    let count = |shape: &[usize]| shape.iter().product::<usize>();
                    let dividend = tensor(&values[..count(left)], left)?.requires_grad(true)?;
                    let divisor = tensor(&values[..count(right)], right)?.requires_grad(true)?;

                    let out = dividend.div_trunc(&divisor)?;
                    assert_eq!(out.shape(), result, "{left:?} / {right:?}");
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
                    dividend.div_trunc(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );
                assert!(dividend.grad().is_none() && divisor.grad().is_none());

                // A zero-size axis against a size other than one is invalid too.
                let empty = tensor(&[], &[0])?;
                assert_eq!(
                    empty.div_trunc(&divisor).err().map(|error| error.kind()),
                    Some(ErrorKind::Shape)
                );

                Ok(())
            }

            #[test]
            fn overflow_underflow_and_the_ieee_classes_are_truncated_in_the_dtype()
            -> Result<(), TensorError> {
                let (max, tiny, normal) = (
                    Float::MAX as f64,
                    Float::from_bits(1) as f64,
                    Float::MIN_POSITIVE as f64,
                );
                let inf = Float::INFINITY;
                let negative_zero = -0.0 as Float;
                let run = |left: &[f64], right: &[f64]| -> Result<Tensor, TensorError> {
                    tensor(left, &[left.len()])?.div_trunc(&tensor(right, &[right.len()])?)
                };

                // An overflowing quotient stays a signed infinity, a quotient above the mantissa
                // range is its own truncation.
                let out = run(
                    &[max, -max, 0.5 * max, 1.0, -1.0, 6.0, max, -max, max],
                    &[0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25, 1.0],
                )?;
                assert_same(
                    &out,
                    &[inf, -inf, inf, inf, -inf, 2.0, -inf, inf, Float::MAX],
                    "overflow",
                );

                // A quotient below one truncates to a zero that keeps its sign.
                let out = run(
                    &[normal, -normal, tiny, -tiny, 1.0, -1.0, normal, 0.9, -0.9],
                    &[2.0, 2.0, 2.0, 2.0, max, max, -3.0, 1.0, 1.0],
                )?;
                let zero = 0.0 as Float;
                assert_same(
                    &out,
                    &[
                        zero,
                        negative_zero,
                        zero,
                        negative_zero,
                        zero,
                        negative_zero,
                        negative_zero,
                        zero,
                        negative_zero,
                    ],
                    "underflow",
                );

                // `0 / 0`, `x / 0`, `inf / inf`, `x / inf` and NaN: no error, the IEEE class.
                let nan = Float::NAN;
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
                    &[
                        nan,
                        nan,
                        inf,
                        inf,
                        nan,
                        nan,
                        zero,
                        negative_zero,
                        nan,
                        negative_zero,
                    ],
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
                    for seed in seeds(5) {
                        let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                        let out = leaf
                            .slice(0, SliceRange::new(0, 5))?
                            .div_trunc(&leaf.slice(0, SliceRange::new(1, 6))?)?;

                        out.backward_with(
                            BackwardOptions::new()
                                .with_seed(tensor(&seed, &[5])?)
                                .with_retain(false),
                        )?;

                        assert_present_zero(leaf.grad(), &[6], "shared leaf");
                    }
                }

                // The whole leaf as both operands.
                let leaf = tensor(&values, &[6])?.requires_grad(true)?;
                leaf.div_trunc(&leaf)?.sum()?.backward()?;
                assert_present_zero(leaf.grad(), &[6], "leaf over itself");

                Ok(())
            }

            #[test]
            fn only_a_requested_operand_receives_a_gradient() -> Result<(), TensorError> {
                let plain = tensor(&[2.0, 4.0], &[2])?;
                let tracked = tensor(&[7.5, -7.5], &[2])?.requires_grad(true)?;
                tracked.div_trunc(&plain)?.sum()?.backward()?;
                assert_present_zero(tracked.grad(), &[2], "dividend only");
                assert!(plain.grad().is_none());

                let tracked = tensor(&[2.0, 4.0], &[2])?.requires_grad(true)?;
                let plain = tensor(&[7.5, -7.5], &[2])?;
                plain.div_trunc(&tracked)?.sum()?.backward()?;
                assert_present_zero(tracked.grad(), &[2], "divisor only");
                assert!(plain.grad().is_none());

                // A broadcast divisor of shape `[1]` and a rank-zero dividend.
                let scalar = tensor(&[7.5], &[])?.requires_grad(true)?;
                let one = tensor(&[0.0], &[1])?.requires_grad(true)?;
                let out = scalar.div_trunc(&one)?;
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
