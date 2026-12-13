//! Complex means retain component width; integer mean keeps its documented F32 divergence.

use crate::dtype::{C64, C128, Complex};
use crate::{BackwardOptions, ReduceOptions, Tensor};

#[test]
fn complex_mean_preserves_dtype_and_divides_nonuniform_seed_components() {
    check_mean::<C64>();
    check_mean::<C128>();
}

fn check_mean<C: Complex>() {
    let values: Vec<C> = [(2.0, -1.0), (4.0, 3.0), (-2.0, 5.0), (0.0, 1.0)]
        .into_iter()
        .map(|(re, im)| C::from_parts(re, im))
        .collect();
    let input = Tensor::from_slice(&values)
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let options = ReduceOptions::new([1], true);

    let output = input.mean_dims(&options).unwrap();

    assert_eq!(output.dtype().identity(), input.dtype().identity());
    assert_eq!(output.shape(), &[2, 1]);
    let actual = output.to_vec::<C>().unwrap();
    assert_eq!(actual[0].parts(), (3.0, 1.0));
    assert_eq!(actual[1].parts(), (-1.0, 3.0));

    let seed = Tensor::from_slice(&[C::from_parts(0.5, -0.75), C::from_parts(-1.0, 0.25)])
        .unwrap()
        .reshape(&[2, 1])
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let actual: Vec<_> = input
        .grad()
        .unwrap()
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .map(Complex::parts)
        .collect();

    assert_eq!(
        actual,
        [(0.25, -0.375), (0.25, -0.375), (-0.5, 0.125), (-0.5, 0.125)]
    );
}

#[test]
fn complex_mean_covers_empty_subnormal_nan_and_strided_tail() {
    check_boundaries::<C64>();
    check_boundaries::<C128>();
}

fn check_boundaries<C: Complex>() {
    let empty = Tensor::from_slice::<C>(&[])
        .unwrap()
        .reshape(&[2, 0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = empty.mean_dims(&ReduceOptions::new([1], false)).unwrap();

    for value in output.to_vec::<C>().unwrap() {
        let (real, imaginary) = value.parts();
        assert!(real.is_nan() && imaginary.is_nan());
    }

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C::from_parts(1.0, 2.0); 2]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(empty.grad().unwrap().to_vec::<C>().unwrap().is_empty());

    let subnormal = if size_of::<C>() == size_of::<C64>() {
        f64::from(f32::from_bits(1))
    } else {
        f64::from_bits(1)
    };

    let values = vec![C::from_parts(subnormal, -subnormal); 65 * 2];
    let strided = Tensor::from_slice(&values)
        .unwrap()
        .reshape(&[65, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();

    for value in strided
        .mean_dims(&ReduceOptions::new([1], false))
        .unwrap()
        .to_vec::<C>()
        .unwrap()
    {
        assert_eq!(value.parts(), (subnormal, -subnormal));
    }

    let output = Tensor::from_slice(&[C::from_parts(f64::INFINITY, f64::NAN)])
        .unwrap()
        .mean()
        .unwrap();
    let value = output.to_vec::<C>().unwrap()[0].parts();
    assert!(value.0.is_nan() && value.1.is_nan());
}

#[test]
fn complex_mean_propagates_nonfinite_cross_terms_in_values_and_seeds() {
    check_nonfinite_division::<C64>();
    check_nonfinite_division::<C128>();
}

fn check_nonfinite_division<C: Complex>() {
    for options in [ReduceOptions::all(), ReduceOptions::new([0], false)] {
        let input = Tensor::from_slice(&[C::from_parts(f64::INFINITY, 1.0); 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.mean_dims(&options).unwrap();
        let (real, imaginary) = output.to_vec::<C>().unwrap()[0].parts();

        assert_eq!(real, f64::INFINITY);
        assert!(imaginary.is_nan());

        let seed = Tensor::from_iter([C::from_parts(f64::INFINITY, f64::NAN)], &[]).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        for value in input.grad().unwrap().to_vec::<C>().unwrap() {
            let (real, imaginary) = value.parts();
            assert!(real.is_nan() && imaginary.is_nan());
        }
    }
}

#[test]
fn integer_mean_keeps_modular_accumulator_and_f32_output() {
    let unsigned = Tensor::from_slice(&[u64::MAX, 2]).unwrap().mean().unwrap();
    assert_eq!(unsigned.to_vec::<f32>().unwrap(), [0.5]);

    let signed = Tensor::from_slice(&[i64::MAX, 1]).unwrap().mean().unwrap();
    assert_eq!(
        signed.to_vec::<f32>().unwrap(),
        [(i64::MIN as f64 / 2.0) as f32]
    );
}
