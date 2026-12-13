use crate::dtype::{Bf16, F16};
use crate::ops::cumsum::tests::test_support::{
    TestElement, assert_values, configuration_invariance, matches, seeded, seeded_columns,
    wide_f32, wide_rows,
};
use crate::{BackwardOptions, Tensor};
use crate::{C64, C128, I64_DTYPE, I128_DTYPE};

#[test]
fn product_overflow_and_signed_zeros_are_checked_and_faults_rejected() {
    let input = Tensor::from_slice(&[f64::MAX, 2.0, 0.5]).unwrap();
    assert_values(
        &input.cumprod(0).unwrap().to_vec::<f64>().unwrap(),
        &[f64::MAX, f64::INFINITY, f64::INFINITY],
    );

    fn check<E: TestElement>() {
        let values = [2.0, 0.0, -1.0].into_iter().map(E::from_double);
        let input = Tensor::from_iter(values, &[3]).unwrap();
        let actual = input.cumprod(0).unwrap().to_vec::<E>().unwrap();
        assert_values(&actual, &[2.0, 0.0, -0.0]);
        let mut fault = actual.clone();
        fault[0] = E::ZERO;
        assert!(!matches(&fault, &actual));
    }

    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}

#[test]
fn products_and_zero_vjps_match_an_independent_prefix_jacobian() {
    seeded_columns::<f64>(true);
    seeded_columns::<F16>(true);
    seeded_columns::<Bf16>(true);

    for values in [
        &[2.0, -1.0, 0.5, 4.0][..],
        &[2.0, 0.0, 3.0, 4.0],
        &[0.0, 3.0, 0.0, 4.0],
        &[2.0, -1.0, 0.0, 0.0],
    ] {
        let seed = [0.5, -1.0, 2.0, -0.5];
        seeded::<f64>(values, &seed, true);
        seeded::<F16>(values, &seed, true);
        seeded::<Bf16>(values, &seed, true);
    }
}

#[test]
fn wide_independent_rows_match_the_prefix_jacobian() {
    wide_rows::<f64>(true);
    wide_rows::<F16>(true);
    wide_rows::<Bf16>(true);
    wide_f32(true);
}

#[test]
fn typed_product_lanes_and_teams_preserve_offsets_tails_and_views() {
    configuration_invariance::<f64>(true);
    configuration_invariance::<F16>(true);
    configuration_invariance::<Bf16>(true);
}

#[test]
fn half_carry_recovers_from_published_overflow_and_underflow() {
    fn check<E: TestElement>(large: f64, small: f64) {
        let input: Vec<_> = [large, 2.0, 0.5].into_iter().map(E::from_double).collect();
        let input = Tensor::from_slice(&input).unwrap();
        let output = input.cumprod(0).unwrap();
        assert_eq!(output.dtype().identity(), input.dtype().identity());
        assert_values(
            &output.to_vec::<E>().unwrap(),
            &[large, f64::INFINITY, large],
        );

        let input: Vec<_> = [small, 0.5, 2.0].into_iter().map(E::from_double).collect();
        assert_values(
            &Tensor::from_slice(&input)
                .unwrap()
                .cumprod(0)
                .unwrap()
                .to_vec::<E>()
                .unwrap(),
            &[small, 0.0, small],
        );
    }

    check::<F16>(65504.0, f64::from(F16::from_bits(1).to_f32()));

    // Two BF16 factors give a finite F32 product above BF16's overflow midpoint.
    let factors = [181.0 * 2.0f64.powi(56), 181.0 * 2.0f64.powi(57), 0.5];
    let values: Vec<_> = factors.into_iter().map(Bf16::from_f64).collect();
    let actual = Tensor::from_slice(&values)
        .unwrap()
        .cumprod(0)
        .unwrap()
        .to_vec::<Bf16>()
        .unwrap();
    assert_values(&actual, &[factors[0], f64::INFINITY, 2.0f64.powi(127)]);

    let small = Bf16::from_bits(1).to_f32();
    let values = [
        Bf16::from_f32(small),
        Bf16::from_f32(0.5),
        Bf16::from_f32(2.0),
    ];
    assert_values(
        &Tensor::from_slice(&values)
            .unwrap()
            .cumprod(0)
            .unwrap()
            .to_vec::<Bf16>()
            .unwrap(),
        &[f64::from(small), 0.0, f64::from(small)],
    );
}

#[test]
fn singleton_zero_infinity_and_nan_have_identity_vjps() {
    fn check<E: TestElement>() {
        for value in [0.0, f64::INFINITY, f64::NAN] {
            let input = Tensor::from_slice(&[E::from_double(value)])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = input.cumprod(0).unwrap();
            assert_values(&output.to_vec::<E>().unwrap(), &[value]);
            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_slice(&[E::from_double(-2.0)]).unwrap()),
                    retain: false,
                })
                .unwrap();
            assert_values(&input.grad().unwrap().to_vec::<E>().unwrap(), &[-2.0]);
        }

        let empty = Tensor::from_iter(std::iter::empty::<E>(), &[0, 3]).unwrap();
        assert!(empty.cumprod(1).unwrap().to_vec::<E>().unwrap().is_empty());
    }

    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}

#[test]
fn integer_products_promote_and_wrap_and_complex_products_follow_the_holomorphic_vjp() {
    let narrow = Tensor::from_slice(&[i8::MAX, 2])
        .unwrap()
        .cumprod(0)
        .unwrap();
    assert_eq!(narrow.dtype().identity(), I64_DTYPE.identity());
    assert_eq!(narrow.to_vec::<i64>().unwrap(), vec![127, 254]);

    let wrapped = Tensor::from_slice(&[i64::MAX, 2])
        .unwrap()
        .cumprod(0)
        .unwrap();
    assert_eq!(
        wrapped.to_vec::<i64>().unwrap(),
        vec![i64::MAX, i64::MAX.wrapping_mul(2)]
    );

    let wide = Tensor::from_slice(&[i128::MAX, 2])
        .unwrap()
        .cumprod(0)
        .unwrap();
    assert_eq!(wide.dtype().identity(), I128_DTYPE.identity());
    assert_eq!(
        wide.to_vec::<i128>().unwrap(),
        vec![i128::MAX, i128::MAX.wrapping_mul(2)]
    );

    let values = [C64::new(1.0, 2.0), C64::new(3.0, -1.0)];
    let product = Tensor::from_slice(&values).unwrap().cumprod(0).unwrap();
    assert_eq!(
        product.to_vec::<C64>().unwrap(),
        vec![C64::new(1.0, 2.0), C64::new(5.0, 5.0)]
    );
}

#[test]
fn complex_product_gradients_cover_smooth_rows_and_signed_zero() {
    let factors = [
        C128::new(2.0, 0.0),
        C128::new(4.0, 0.0),
        C128::new(8.0, 0.0),
    ];
    let smooth = Tensor::from_slice(&factors)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    smooth
        .cumprod(0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C128::new(1.0, 0.0); 3]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        smooth.grad().unwrap().to_vec::<C128>().unwrap(),
        vec![
            C128::new(37.0, 0.0),
            C128::new(18.0, 0.0),
            C128::new(8.0, 0.0)
        ]
    );

    let broken = [
        C128::new(2.0, 0.0),
        C128::new(0.0, 0.0),
        C128::new(4.0, 0.0),
    ];
    let zeroed = Tensor::from_slice(&broken)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    zeroed
        .cumprod(0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C128::new(1.0, 0.0); 3]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        zeroed.grad().unwrap().to_vec::<C128>().unwrap(),
        vec![
            C128::new(1.0, 0.0),
            C128::new(10.0, 0.0),
            C128::new(0.0, 0.0)
        ]
    );

    let signed_zero = [
        C128::new(2.0, 0.0),
        C128::new(-0.0, 0.0),
        C128::new(4.0, 0.0),
        C128::new(0.0, 0.0),
        C128::new(4.0, 0.0),
    ];
    let several = Tensor::from_slice(&signed_zero)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    several
        .cumprod(0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C128::new(1.0, 0.0); 5]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        several.grad().unwrap().to_vec::<C128>().unwrap(),
        vec![
            C128::new(1.0, 0.0),
            C128::new(10.0, 0.0),
            C128::new(0.0, 0.0),
            C128::new(0.0, 0.0),
            C128::new(0.0, 0.0)
        ]
    );
}
