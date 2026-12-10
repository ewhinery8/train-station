use train_station::{
    BF16_DTYPE, BackwardOptions, C64_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    Tensor,
};

use crate::support::{round, staged_quotient, tensor, values};

fn canonical_bits(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                f32::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

fn half_vector(values: &[f32], dtype: &Dtype) -> Tensor {
    tensor(values, &[values.len()], dtype)
}

/// Half `fmod` is the exact F32 `fmod` of the widened operands narrowed back: ±0 follows the
/// dividend, a zero divisor (including a converted integer zero) is NaN, `fmod(x, ±inf)` is `x`,
/// `fmod(±inf, y)` is NaN, and a divisor that is one element is half-converted like any other.
#[test]
fn half_fmod_ieee_edges_zero_divisors_and_converted_scalars() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let dividends = [
            7.5,
            -7.5,
            5.0,
            -0.0,
            0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            3.0,
            -3.0,
            1.0e-6,
            100.0,
        ]
        .map(|value| round(value, dtype));
        let divisors = [
            2.0,
            2.0,
            0.0,
            3.0,
            -0.0,
            2.0,
            2.0,
            2.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.3,
            f32::NAN,
        ]
        .map(|value| round(value, dtype));

        let left = half_vector(&dividends, dtype);
        let out = left.fmod(&half_vector(&divisors, dtype)).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());

        let expected: Vec<f32> = dividends
            .iter()
            .zip(&divisors)
            .map(|(&a, &b)| round(a % b, dtype))
            .collect();

        assert_eq!(
            canonical_bits(&values(&out)),
            canonical_bits(&expected),
            "{dtype:?}"
        );

        // Signed zeros of the dividend survive, and a zero or infinite-dividend result is NaN.
        assert_eq!(values(&out)[3].to_bits(), (-0.0f32).to_bits());
        assert!(values(&out)[2].is_nan() && values(&out)[5].is_nan());

        // Infinity as a divisor leaves the dividend.
        assert_eq!(values(&out)[8], 3.0);
        assert_eq!(values(&out)[9], -3.0);

        // A single-element divisor of any layout and of another real dtype is converted to the
        // half like every operand: no divisor class exists for `fmod`.
        let vector = half_vector(&[7.5, -7.5, 100.0, 2049.0], dtype);
        let wide = Tensor::scalar(0.1f32).unwrap();
        let converted = round(0.1, dtype);
        let out = vector.fmod(&wide).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());
        let expected: Vec<f32> = values(&vector)
            .iter()
            .map(|&a| round(a % converted, dtype))
            .collect();
        assert_eq!(values(&out), expected);

        let big = Tensor::scalar(2049i32).unwrap();
        let converted = round(2049.0, dtype);
        let expected: Vec<f32> = values(&vector)
            .iter()
            .map(|&a| round(a % converted, dtype))
            .collect();
        assert_eq!(values(&vector.fmod(&big).unwrap()), expected);

        let overflow = Tensor::scalar(70_000i32).unwrap();
        let out = vector.fmod(&overflow).unwrap();
        let limit = round(70_000.0, dtype);
        let expected: Vec<f32> = values(&vector)
            .iter()
            .map(|&a| round(a % limit, dtype))
            .collect();
        assert_eq!(values(&out), expected);

        let one = half_vector(&[2.5], dtype);
        let expected: Vec<f32> = values(&vector).iter().map(|&a| a % 2.5).collect();
        assert_eq!(values(&vector.fmod(&one).unwrap()), expected);

        let zero = Tensor::scalar(0i32).unwrap();
        assert!(
            values(&vector.fmod(&zero).unwrap())
                .iter()
                .all(|value| value.is_nan())
        );

        // An integer vector gives the half; the other half still promotes to F32.
        let ints = Tensor::from_slice(&[3i32, 4, 5, 6]).unwrap();
        let out = vector.fmod(&ints).unwrap();
        assert_eq!(out.dtype().identity(), dtype.identity());
        let expected: Vec<f32> = values(&vector)
            .iter()
            .zip([3.0, 4.0, 5.0, 6.0])
            .map(|(&value, divisor)| round(value % divisor, dtype))
            .collect();
        assert_eq!(values(&out), expected);

        let other = if dtype.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };

        assert_eq!(
            vector
                .fmod(&half_vector(&[1.0; 4], other))
                .unwrap()
                .dtype()
                .identity(),
            F32_DTYPE.identity()
        );
        assert_eq!(
            vector
                .fmod(&half_vector(&[1.0; 4], &F32_DTYPE))
                .unwrap()
                .dtype()
                .identity(),
            F32_DTYPE.identity()
        );
    }
}

/// In-place forms of half `fmod`: `fmod_` agrees with the functional form, the snapshot leaves
/// earlier handles unchanged, and a failed call (wrong dtype or shape) leaves the previous value in
/// place. `%` and `%=` are the floor `remainder`, which answers the half floor rule
/// (R03.02d06m01), never the truncating `fmod` answer.
#[test]
fn half_fmod_in_place_forms_and_failed_update_state() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = half_vector(&[7.5, -7.5, 9.0, -9.0], dtype);
        let right = half_vector(&[2.0, 2.0, -4.0, 0.0], dtype);

        let expected = canonical_bits(&values(&left.fmod(&right).unwrap()));
        let mut target = left.clone();
        let before = left.clone();
        target.fmod_(&right).unwrap();
        assert_eq!(canonical_bits(&values(&target)), expected);
        assert_eq!(values(&before), [7.5, -7.5, 9.0, -9.0]);

        // `%` and `%=` are the floor remainder: the sign of the divisor, not `fmod`'s.
        let floor = canonical_bits(&values(&(&left % &right)));
        assert_eq!(
            floor,
            canonical_bits(&values(&left.remainder(&right).unwrap()))
        );
        assert_ne!(floor, expected);

        let mut target = left.clone();
        target %= &right;
        assert_eq!(canonical_bits(&values(&target)), floor);
        assert_eq!(values(&left), [7.5, -7.5, 9.0, -9.0]);

        // A divisor that broadcasts into this handle works, one that would expand it does not.
        let mut target = left.clone();
        target.fmod_(&half_vector(&[2.0], dtype)).unwrap();
        assert_eq!(values(&target), [1.5, -1.5, 1.0, -1.0]);

        let mut target = half_vector(&[5.0], dtype);
        let wide = half_vector(&[2.0, 3.0], dtype);
        assert!(target.fmod_(&wide).is_err());
        assert_eq!(values(&target), [5.0]);
        let mut target = left.clone();

        // A wider real float is accepted (ATen's `canCast`, R03.03b04f01b02a): the remainder is
        // computed in F32 and rounds once into the half. A complex divisor is refused.
        let mut wider = left.clone();
        wider
            .fmod_(&tensor(&[2.0, 2.0, -4.0, 1.0], &[4], &F32_DTYPE))
            .unwrap();
        assert_eq!(values(&wider), [1.5, -1.5, 1.0, -0.0]);

        let wrong = Tensor::from_iter([2.0_f64; 4], &[4])
            .unwrap()
            .cast(&C64_DTYPE)
            .unwrap();
        assert_eq!(target.fmod_(&wrong).err().unwrap().kind(), ErrorKind::Dtype);
        assert_eq!(values(&target), [7.5, -7.5, 9.0, -9.0]);

        let shorter = half_vector(&[2.0, 2.0, 2.0], dtype);
        assert_eq!(
            target.fmod_(&shorter).err().unwrap().kind(),
            ErrorKind::Shape
        );
        assert_eq!(values(&target), [7.5, -7.5, 9.0, -9.0]);
    }
}

/// The half `fmod` VJP: the dividend cotangent is the seed (half, broadcast-reduced in the
/// half), the divisor cotangent is `-seed * trunc(a / b)` with the quotient of the half
/// `div_trunc` of the operands as given, so a vector divisor takes the rounding class of a vector
/// and a single-element divisor the single-element class; zero divisors give the infinite or NaN
/// products ATen composes, in each requested-gradient subset.
#[test]
fn half_fmod_seeded_vjp_composes_the_half_div_trunc() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let dividends =
            [7.5, -7.5, 9.0, -9.0, 5.0, 0.0, -0.0, f32::INFINITY, 6.0].map(|v| round(v, dtype));
        let divisors = [2.0, 2.0, -4.0, -4.0, 0.0, 3.0, 3.0, 2.0, -0.0].map(|v| round(v, dtype));
        let seeds = [1.5, -2.0, 0.5, -0.25, 2.0, 0.0, -1.0, 1.0, 0.0].map(|v| round(v, dtype));

        for (want_left, want_right) in [(true, true), (true, false), (false, true)] {
            let left = half_vector(&dividends, dtype)
                .requires_grad(want_left)
                .unwrap();
            let right = half_vector(&divisors, dtype)
                .requires_grad(want_right)
                .unwrap();

            let out = left.fmod(&right).unwrap();
            assert_eq!(out.dtype().identity(), dtype.identity());

            out.backward_with(BackwardOptions::new().with_seed(half_vector(&seeds, dtype)))
                .unwrap();

            if want_left {
                let grad = left.grad().unwrap();
                assert_eq!(grad.dtype().identity(), dtype.identity());
                assert_eq!(canonical_bits(&values(&grad)), canonical_bits(&seeds));
            } else {
                assert!(left.grad().is_none());
            }

            if want_right {
                let grad = right.grad().unwrap();
                assert_eq!(grad.dtype().identity(), dtype.identity());
                let expected: Vec<f32> = dividends
                    .iter()
                    .zip(&divisors)
                    .zip(&seeds)
                    .map(|((&a, &b), &g)| round(-g * staged_quotient((a, b), false, dtype), dtype))
                    .collect();
                assert_eq!(canonical_bits(&values(&grad)), canonical_bits(&expected));
                // A zero divisor gives an infinity, or NaN where the seed is zero.
                assert_eq!(values(&grad)[4], f32::NEG_INFINITY);
                assert!(values(&grad)[8].is_nan());
            }
        }

        // A single-element divisor takes the single-element class, and a broadcast reduces the
        // divisor cotangent in the half. A dividend where the classes disagree is paired with a
        // zero, so the reduction adds one nonzero term exactly.
        let mut chosen = None;

        for divisor in [0.7f32, 3.0, 5.5] {
            let divisor = round(divisor, dtype);
            for index in 1..=37 {
                let value = round(index as f32 * 3.7 + 100.0, dtype);
                let general = staged_quotient((value, divisor), false, dtype);
                let single = staged_quotient((value, divisor), true, dtype);
                if general != single && chosen.is_none() {
                    chosen = Some((value, divisor, single, general));
                }
            }
        }

        let (value, divisor, single, general) = chosen.expect("no dividend separates the classes");
        let left = half_vector(&[value, 0.0], dtype)
            .requires_grad(true)
            .unwrap();
        let right = half_vector(&[divisor], dtype).requires_grad(true).unwrap();

        let out = left.fmod(&right).unwrap();
        out.backward_with(BackwardOptions::new().with_seed(half_vector(&[1.0; 2], dtype)))
            .unwrap();

        let grad = right.grad().unwrap();
        assert_eq!(grad.shape(), [1]);
        assert_eq!(grad.dtype().identity(), dtype.identity());
        assert_ne!(single, general);
        assert_eq!(values(&grad), [-single]);
        assert_eq!(values(&left.grad().unwrap()), [1.0; 2]);

        // The same dividend against a vector divisor takes the general class.
        let left = half_vector(&[value, 0.0], dtype);
        let right = half_vector(&[divisor; 2], dtype)
            .requires_grad(true)
            .unwrap();
        left.fmod(&right)
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(half_vector(&[1.0; 2], dtype)))
            .unwrap();
        assert_eq!(values(&right.grad().unwrap()), [-general, -0.0]);

        // The dividend cotangent reduces over the broadcast axis in the half.
        let left = tensor(&[1.0, 2.0, 3.0], &[3, 1], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[4.0, 5.0], &[1, 2], dtype)
            .requires_grad(true)
            .unwrap();
        let out = left.fmod(&right).unwrap();
        assert_eq!(out.shape(), [3, 2]);
        out.backward_with(BackwardOptions::new().with_seed(tensor(
            &[1.0, 2.0, -1.0, 0.5, 2.0, 1.0],
            &[3, 2],
            dtype,
        )))
        .unwrap();
        assert_eq!(values(&left.grad().unwrap()), [3.0, -0.5, 3.0]);
        // trunc(a / b) is 0 for every pair here, so the divisor cotangent is a signed zero sum.
        let grad = right.grad().unwrap();
        assert_eq!(grad.shape(), [1, 2]);
        assert!(values(&grad).iter().all(|value| *value == 0.0));
    }
}

/// A tracked rank-zero divisor of another real dtype keeps its original value in the half
/// `fmod` derivative (ATen's `-grad * self.div(other, "trunc")` on the unpromoted operands):
/// the single-element quotient divides by the divisor's F32 value, never by its rounding to the
/// half, the gradient returns in the divisor's own dtype, and the forward value still converts the
/// divisor to the half. Values that are half-representable agree with the converted call.
#[test]
fn half_fmod_divisor_cotangent_reads_the_original_rank_zero_divisor() {
    let mut separated = 0;
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let other_half = if dtype.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };

        for original in [0.7f32, 0.3, 5.3, 3.0] {
            let cells: [(Tensor, f32); 3] = [
                (Tensor::scalar(original).unwrap(), original),
                (Tensor::scalar(f64::from(original)).unwrap(), original),
                (
                    tensor(&[original], &[], other_half),
                    round(original, other_half),
                ),
            ];

            for (divisor, given) in cells {
                let converted = round(given, dtype);
                let quotient =
                    |value: f32, divisor: f32| staged_quotient((value, divisor), true, dtype);

                let value = (1..=200)
                    .map(|index| round(index as f32 * 3.7 + 100.0, dtype))
                    .find(|&value| quotient(value, given) != quotient(value, converted));

                let Some(value) = value else {
                    assert_eq!(given, converted, "{dtype:?} {original}");
                    continue;
                };

                separated += 1;
                let (original_quotient, converted_quotient) =
                    (quotient(value, given), quotient(value, converted));

                for (want_left, want_right) in [(true, true), (false, true)] {
                    let left = half_vector(&[value, 0.0], dtype)
                        .requires_grad(want_left)
                        .unwrap();
                    let right = divisor.detach().requires_grad(want_right).unwrap();

                    let out = left.fmod(&right).unwrap();
                    assert_eq!(out.dtype().identity(), dtype.identity());

                    let forward = half_vector(&[value, 0.0], dtype)
                        .fmod(&divisor.detach().cast(dtype).unwrap())
                        .unwrap();
                    assert_eq!(
                        canonical_bits(&values(&out)),
                        canonical_bits(&values(&forward))
                    );

                    out.backward_with(
                        BackwardOptions::new().with_seed(half_vector(&[1.0; 2], dtype)),
                    )
                    .unwrap();

                    let grad = right.grad().unwrap();
                    assert_eq!(grad.shape(), [] as [usize; 0]);
                    assert_eq!(grad.dtype().identity(), divisor.dtype().identity());

                    let actual = if grad.dtype().identity() == F64_DTYPE.identity() {
                        grad.to_vec::<f64>().unwrap()[0] as f32
                    } else {
                        values(&grad)[0]
                    };
                    assert_eq!(actual, -original_quotient, "{dtype:?} {given}");
                    assert_ne!(actual, -converted_quotient);

                    if want_left {
                        assert_eq!(values(&left.grad().unwrap()), [1.0; 2]);
                    } else {
                        assert!(left.grad().is_none());
                    }
                }

                // Only the dividend tracked: the divisor needs no cotangent.
                let left = half_vector(&[value, 0.0], dtype)
                    .requires_grad(true)
                    .unwrap();
                left.fmod(&divisor.detach())
                    .unwrap()
                    .backward_with(BackwardOptions::new().with_seed(half_vector(&[1.0; 2], dtype)))
                    .unwrap();
                assert_eq!(values(&left.grad().unwrap()), [1.0; 2]);
            }
        }
    }
    assert!(
        separated > 0,
        "no divisor separated the original from its conversion"
    );
}
