//! A half `remainder` over a tracked rank-zero divisor of another dtype: the forward value uses
//! the divisor rounded to the half, the divisor gradient reads it as given (ATen's
//! `-grad * self.div(other, "floor")` on the unpromoted operands) and returns in its dtype.

use crate::dtype::{BF16_DTYPE, DtypeIdentity, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::{BackwardOptions, Tensor};

const DIVIDENDS: [f32; 6] = [3.0, 6.0, 9.0, 0.5, -3.0, 7.0];
const SEEDS: [f32; 6] = [1.5, -2.0, 0.5, 4.0, -1.0, 0.25];

fn half_tensor(identity: DtypeIdentity, values: &[f32]) -> Tensor {
    let wide = Tensor::from_slice(values).unwrap();
    if identity == F16_DTYPE.identity() {
        wide.cast(&F16_DTYPE).unwrap()
    } else {
        wide.cast(&BF16_DTYPE).unwrap()
    }
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

/// The expected divisor gradient: the half `div_floor` quotient of the dividend over the divisor
/// read at its original F32 value, the seed times it rounded once, negated, summed in the half.
fn expected(dividend: &Tensor, seed: &Tensor, divisor: f32) -> f32 {
    let half = dividend.dtype();
    let wide = dividend.cast(&F32_DTYPE).unwrap();
    let quotient = wide
        .div_floor(&Tensor::scalar(divisor).unwrap())
        .unwrap()
        .cast(half)
        .unwrap();
    let products = seed.mul(&quotient).unwrap();
    let negated = products
        .mul(&Tensor::scalar(-1.0f32).unwrap().cast(half).unwrap())
        .unwrap();

    values(&negated.sum().unwrap())[0]
}

fn run(half: &crate::dtype::Dtype, divisor: Tensor, value: f32) -> (Tensor, Tensor, Tensor, f32) {
    let dividend = half_tensor(half.identity(), &DIVIDENDS)
        .requires_grad(true)
        .unwrap();
    let divisor = divisor.requires_grad(true).unwrap();
    let seed = half_tensor(half.identity(), &SEEDS);
    let want = expected(&dividend.detach(), &seed, value);

    let remainder = dividend.remainder(&divisor).unwrap();
    assert_eq!(remainder.dtype().identity(), half.identity());

    remainder
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    (dividend, divisor, remainder, want)
}

#[test]
fn a_rank_zero_wider_divisor_is_read_at_its_original_value_in_its_gradient() {
    // 0.1 and 0.3 are not halves: dividing by the half rounding changes some floor quotients.
    let mut differing = 0;
    for half in [&F16_DTYPE, &BF16_DTYPE] {
        for value in [0.1f32, 0.3, 3.0001] {
            for divisor in [
                Tensor::scalar(value).unwrap(),
                Tensor::scalar(f64::from(value)).unwrap(),
            ] {
                let divisor_dtype = divisor.dtype().identity();
                let (dividend, divisor, remainder, want) = run(half, divisor, value);

                // The forward value divides by the divisor rounded to the half, as the
                // promoted call does.
                let rounded = divisor.detach().cast(half).unwrap();
                let promoted = dividend.detach().remainder(&rounded).unwrap();
                assert_eq!(values(&remainder), values(&promoted));

                // The dividend receives the seed; the divisor's gradient keeps its dtype.
                let dividend_gradient = dividend.grad().unwrap();
                assert_eq!(dividend_gradient.dtype().identity(), half.identity());
                assert_eq!(
                    values(&dividend_gradient),
                    SEEDS.map(|seed| values(&half_tensor(half.identity(), &[seed]))[0])
                );

                let gradient = divisor.grad().unwrap();
                assert_eq!(gradient.dtype().identity(), divisor_dtype);
                assert!(gradient.shape().is_empty());
                let got = values(&gradient)[0];
                assert_eq!(got.to_bits(), want.to_bits(), "{} {value}", half.name());

                let seed = half_tensor(half.identity(), &SEEDS);
                let as_promoted = expected(&dividend.detach(), &seed, values(&rounded)[0]);
                differing += usize::from(as_promoted.to_bits() != want.to_bits());
            }
        }
    }

    assert!(
        differing > 0,
        "the original and the rounded divisor must differ somewhere"
    );
}

#[test]
fn an_integer_divisor_and_untracked_or_dimensioned_calls_take_the_ordinary_path() {
    let dividend = half_tensor(F16_DTYPE.identity(), &DIVIDENDS)
        .requires_grad(true)
        .unwrap();

    // An integer carries no gradient; an untracked divisor records only the dividend edge.
    let integer = Tensor::scalar(3i32).unwrap();
    let from_integer = dividend.remainder(&integer).unwrap();
    assert_eq!(from_integer.dtype().identity(), F16_DTYPE.identity());
    let untracked = Tensor::scalar(0.3f32).unwrap();
    let from_float = dividend.remainder(&untracked).unwrap();
    assert_eq!(from_float.dtype().identity(), F16_DTYPE.identity());

    // A dimensioned F32 divisor makes the result F32 and is served by the ordinary promotion.
    let dimensioned = Tensor::from_slice(&[0.3f32; 6]).unwrap();
    let wide = dividend.remainder(&dimensioned).unwrap();
    assert_eq!(wide.dtype().identity(), F32_DTYPE.identity());

    // Two rank-zero floats promote to the wider dtype, so no half call is involved.
    let pair = Tensor::scalar(F16::from_f32(7.0)).unwrap();
    let wider = Tensor::scalar(2.0f64).unwrap().requires_grad(true).unwrap();
    assert_eq!(
        pair.remainder(&wider).unwrap().dtype().identity(),
        F64_DTYPE.identity()
    );
}
