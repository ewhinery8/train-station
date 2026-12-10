use train_station::{
    BF16_DTYPE, BackwardOptions, Bool, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor,
};

use crate::support::{half_bits, round, staged_quotient, tensor, values};

fn half_scalar(value: f32, dtype: &Dtype) -> Tensor {
    tensor(&[value], &[], dtype)
}

fn same_value(actual: f32, expected: f32) -> bool {
    actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan())
}

/// A half quotient truncates in one of two classes chosen by the divisor's layout: a divisor that
/// is a single element (rank zero, `[1]`, or an expanded view) truncates in F32 before the half
/// rounding, every other divisor rounds the quotient to the half first. The classes separate where
/// half rounding carries a quotient across an integer.
#[test]
fn half_div_trunc_classes_follow_the_divisor_layout() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let dividends: Vec<f32> = (1..=37)
            .map(|index| round(index as f32 * 3.7 + 100.0, dtype))
            .collect();
        let left = tensor(&dividends, &[37], dtype);
        let mut separated = 0;

        for divisor in [0.7f32, 3.0, 5.5] {
            let divisor = round(divisor, dtype);
            let vector = tensor(&[divisor; 37], &[37], dtype);

            let general: Vec<f32> = dividends
                .iter()
                .map(|&value| staged_quotient((value, divisor), false, dtype))
                .collect();
            let single: Vec<f32> = dividends
                .iter()
                .map(|&value| staged_quotient((value, divisor), true, dtype))
                .collect();
            separated += general.iter().zip(&single).filter(|(a, b)| a != b).count();

            let out = left.div_trunc(&vector).unwrap();
            assert_eq!(out.dtype().identity(), dtype.identity());
            assert_eq!(values(&out), general, "{divisor} vector");

            let scalars = [
                half_scalar(divisor, dtype),
                tensor(&[divisor], &[1], dtype),
                tensor(&[divisor], &[1, 1], dtype).reshape(&[1]).unwrap(),
                tensor(&[divisor], &[1], dtype).expand(&[37]).unwrap(),
            ];

            for (index, scalar) in scalars.iter().enumerate() {
                let out = left.div_trunc(scalar).unwrap();
                assert_eq!(values(&out), single, "{divisor} single {index}");
            }
        }

        assert!(separated > 0, "the divisors never separate the classes");
    }
}

/// IEEE edges of a half quotient: NaN and infinity operands, signed zero quotients keeping the
/// sign of the true quotient, a zero divisor giving a signed infinity (or NaN for `0 / 0`) with
/// no error, overflow to infinity, and a half subnormal.
#[test]
fn half_div_trunc_ieee_edges_zero_divisors_and_subnormals() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let dividends = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            3.0,
            0.25,
            -0.25,
        ];
        let divisors = [
            0.0,
            0.0,
            -0.0,
            -0.0,
            2.0,
            2.0,
            f32::INFINITY,
            f32::NAN,
            4.0,
            4.0,
        ];

        let left = tensor(&dividends, &[10], dtype);
        let right = tensor(&divisors, &[10], dtype);

        let expected: Vec<f32> = dividends
            .iter()
            .zip(&divisors)
            .map(|(&a, &b)| staged_quotient((a, b), false, dtype))
            .collect();

        let out = values(&left.div_trunc(&right).unwrap());

        for (index, (actual, want)) in out.iter().zip(&expected).enumerate() {
            assert!(same_value(*actual, *want), "{index}: {actual} vs {want}");
        }

        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(out[2], f32::NEG_INFINITY);
        assert_eq!(out[3], f32::INFINITY);

        // A negative quotient that truncates to zero keeps its sign.
        assert_eq!(out[9].to_bits(), (-0.0f32).to_bits());

        // The same zero divisors through the single-element class.
        let zero = half_scalar(0.0, dtype);
        let out = values(
            &tensor(&[1.0, -1.0, 0.0], &[3], dtype)
                .div_trunc(&zero)
                .unwrap(),
        );
        assert_eq!(out[..2], [f32::INFINITY, f32::NEG_INFINITY]);
        assert!(out[2].is_nan());

        // Overflow rounds to infinity; the smallest subnormal over two is a signed zero.
        let big = tensor(&[round(f32::MAX, dtype), 1.0], &[2], dtype);
        let tiny = half_bits(&[1, 1], dtype);
        let small = tensor(&[0.5, 0.5], &[2], dtype);
        let out = values(&big.div_trunc(&small).unwrap());
        assert_eq!(out[0], f32::INFINITY);
        assert_eq!(out[1], 2.0);
        let out = values(&tiny.div_trunc(&tensor(&[2.0, -2.0], &[2], dtype)).unwrap());
        assert_eq!(out[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[1].to_bits(), (-0.0f32).to_bits());
    }
}

/// A rank-zero divisor of another real dtype is read at its original value, never rounded to the
/// half first, and the dividend is the half-converted operand; a dimensioned divisor of that dtype
/// promotes the pair to F32 as before, a rank-zero dividend rounds to the half, and F32/F64
/// halves keep their wider result.
#[test]
fn half_div_trunc_rank_zero_original_divisors_and_f32_promoted_controls() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let threshold = if dtype.identity() == F16_DTYPE.identity() {
            2048.0
        } else {
            256.0
        };

        let dividends = [threshold, threshold * 2.0, 3.0, -threshold];
        let vector = tensor(&dividends, &[4], dtype);
        let integer = Tensor::scalar(threshold as i32 + 1).unwrap();

        // The integer does not fit the half: its original value divides, 2048 / 2049 truncates
        // to 0, where the half-converted divisor 2048 would give 1.
        let out = vector.div_trunc(&integer).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());

        let expected: Vec<f32> = dividends
            .iter()
            .map(|&value| staged_quotient((value, threshold + 1.0), true, dtype))
            .collect();
        assert_eq!(values(&out), expected);
        assert_eq!(values(&out)[0], 0.0);

        for scalar in [
            tensor(&[0.1], &[], &F32_DTYPE),
            tensor(&[0.1], &[], &F64_DTYPE),
            tensor(&[0.1], &[], dtype),
        ] {
            let divisor = scalar.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()[0];

            let expected: Vec<f32> = dividends
                .iter()
                .map(|&value| staged_quotient((value, divisor), true, dtype))
                .collect();

            assert_eq!(values(&vector.div_trunc(&scalar).unwrap()), expected);
        }

        let flag = Tensor::scalar(Bool(1)).unwrap();
        assert_eq!(values(&vector.div_trunc(&flag).unwrap()), dividends);

        // The other half format as a rank-zero divisor keeps its own value (a BF16 divisor
        // above the F16 maximum would be infinity if converted first).
        let other = if dtype.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };
        let scalar = half_scalar(1.5, other);
        assert_eq!(
            values(&vector.div_trunc(&scalar).unwrap()),
            dividends
                .iter()
                .map(|&value| staged_quotient((value, 1.5), true, dtype))
                .collect::<Vec<_>>()
        );

        let huge = tensor(&[1.0e5], &[], &BF16_DTYPE);
        if dtype.identity() == F16_DTYPE.identity() {
            let out = values(&vector.div_trunc(&huge).unwrap());
            assert!(out.iter().all(|value| *value == 0.0), "{out:?}");
        }

        // A rank-zero dividend of another dtype rounds to the half; the divisor vector is general.
        let dividend = Tensor::scalar(threshold as i32 + 1).unwrap();
        let divisors = tensor(&[1.0, 3.0], &[2], dtype);
        let out = dividend.div_trunc(&divisors).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());

        let rounded = round(threshold + 1.0, dtype);
        assert_eq!(
            values(&out),
            [
                staged_quotient((rounded, 1.0), false, dtype),
                staged_quotient((rounded, 3.0), false, dtype)
            ]
        );

        // An integer vector gives the half: each integer converts to it, the divisor vector
        // is general.
        let ints = Tensor::from_slice(&[7i32, -7, 9, 4]).unwrap();
        let out = vector.div_trunc(&ints).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());

        let expected: Vec<f32> = dividends
            .iter()
            .zip([7.0, -7.0, 9.0, 4.0])
            .map(|(&value, divisor)| staged_quotient((value, divisor), false, dtype))
            .collect();
        assert_eq!(values(&out), expected);
        assert_eq!(values(&out)[2], 0.0);

        // Same-rank mixed pairs with a float keep their wider result.
        let wide = tensor(&[1.5; 4], &[4], &F32_DTYPE);
        assert_eq!(
            vector.div_trunc(&wide).unwrap().dtype().identity(),
            F32_DTYPE.identity()
        );
        let double = tensor(&[1.5; 4], &[4], &F64_DTYPE);
        assert_eq!(
            vector.div_trunc(&double).unwrap().dtype().identity(),
            F64_DTYPE.identity()
        );
        let mixed = if dtype.identity() == F16_DTYPE.identity() {
            tensor(&[1.5; 4], &[4], &BF16_DTYPE)
        } else {
            tensor(&[1.5; 4], &[4], &F16_DTYPE)
        };
        assert_eq!(
            vector.div_trunc(&mixed).unwrap().dtype().identity(),
            F32_DTYPE.identity()
        );

        // An in-place update keeps the half dtype for a same-dtype or rank-zero operand.
        let mut target = tensor(&dividends, &[4], dtype);
        target.div_trunc_(&tensor(&[3.0; 4], &[4], dtype)).unwrap();
        assert_eq!(target.dtype().identity(), dtype.identity());
        target.div_trunc_(&integer).unwrap();
        assert_eq!(target.dtype().identity(), dtype.identity());

        // An integer vector now gives the half, so it updates the half target in place; an
        // integer target cannot take a half source.
        target.div_trunc_(&ints).unwrap();
        assert_eq!(target.dtype().identity(), dtype.identity());

        let mut integer_target = Tensor::from_slice(&[7i32, -7, 9, 4]).unwrap();
        assert_eq!(
            integer_target.div_trunc_(&vector).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    }
}

/// Every tracked half `div_trunc` operand, including a rank-zero divisor of another dtype that
/// divides as given, receives a present positive zero of its own shape and dtype, whatever the seed.
#[test]
fn half_div_trunc_gradients_are_present_zeros_in_each_operand_dtype() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[7.0, -7.0, 9.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[2.0], &[1], dtype).requires_grad(true).unwrap();
        let output = left.div_trunc(&right).unwrap();
        let seed = tensor(&[f32::NAN, f32::INFINITY, -1.0], &[3], dtype);

        output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        for (operand, shape) in [(&left, &[3][..]), (&right, &[1][..])] {
            let gradient = operand.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_eq!(gradient.shape(), shape);
            assert!(values(&gradient).iter().all(|v| v.to_bits() == 0));
        }

        let divisor = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        let output = left.div_trunc(&divisor).unwrap();
        assert_eq!(values(&output), [3.0, -3.0, 4.0]);
        output.sum().unwrap().backward().unwrap();

        let gradient = divisor.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(gradient.to_vec::<f32>().unwrap(), [0.0]);

        assert!(
            values(&left.grad().unwrap())
                .iter()
                .all(|v| v.to_bits() == 0)
        );
    }
}

/// Half `div_trunc` writes a fresh packed output, leaves its operands and a recorded gradient
/// untouched, reports a shape error without state, and leaves the integer and wider-float
/// quotients (including the integer zero-divisor error) unchanged.
#[test]
fn half_div_trunc_is_recoverable_and_leaves_siblings_unchanged() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[7.0, -7.0, 9.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[2.0, 2.0, 4.0], &[3], dtype);
        let alias = left.clone();
        let loss = left.square().unwrap().sum().unwrap();

        let output = left.div_trunc(&right).unwrap();
        assert_eq!(values(&output), [3.0, -3.0, 2.0]);
        assert!(output.retain_grad().is_ok());
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        assert_eq!(values(&alias.grad().unwrap()), [14.0, -14.0, 18.0]);
        assert_eq!(values(&left), [7.0, -7.0, 9.0]);

        let scalar = Tensor::scalar(2i32).unwrap();
        assert!(left.div_trunc(&scalar).unwrap().retain_grad().is_ok());

        let wrong = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], dtype);
        assert_eq!(
            left.div_trunc(&wrong).err().unwrap().kind(),
            ErrorKind::Shape
        );
        assert_eq!(values(&left.div_trunc(&right).unwrap()), [3.0, -3.0, 2.0]);
        assert_eq!(values(&right.div_trunc(&left).unwrap()), [0.0, -0.0, 0.0]);
        assert_eq!(values(&left.div(&right).unwrap()), [3.5, -3.5, 2.25]);
    }

    let integers = Tensor::from_slice(&[7i32, 5]).unwrap();
    let zero = Tensor::from_slice(&[2i32, 0]).unwrap();

    assert_eq!(
        integers
            .div_trunc(&zero)
            .and_then(|out| out.to_vec::<i32>())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Execution
    );

    let floats = tensor(&[7.0, 5.0], &[2], &F32_DTYPE);
    let zero = tensor(&[2.0, 0.0], &[2], &F32_DTYPE);

    assert_eq!(
        floats.div_trunc(&zero).unwrap().to_vec::<f32>().unwrap(),
        [3.0, f32::INFINITY]
    );
}
