pub(crate) mod test_support;

use crate::dtype::{Bf16, F16};
use crate::ops::cumsum::tests::test_support::{
    TestElement, assert_values, configuration_invariance, matches, seeded, seeded_columns,
    wide_f32, wide_rows,
};
use crate::ops::shared::int::vector::scan_lane_vectorizes;
use crate::{BackwardOptions, Tensor};
use crate::{Bool, C64, C128, ErrorKind, I64_DTYPE, I128_DTYPE, U128_DTYPE};

#[test]
fn f64_and_half_forward_keep_dtype_and_carry_precision() {
    let wide = Tensor::from_slice(&[1.0f64, f64::EPSILON, -1.0]).unwrap();
    assert_values(
        &wide.cumsum(-1).unwrap().to_vec::<f64>().unwrap(),
        &[1.0, 1.0 + f64::EPSILON, f64::EPSILON],
    );

    fn half<E: TestElement>() {
        let values: Vec<_> = [2048.0, 1.0, -2048.0]
            .into_iter()
            .map(E::from_double)
            .collect();
        let input = Tensor::from_slice(&values).unwrap();
        let output = input.cumsum(0).unwrap();
        assert_eq!(input.dtype().identity(), output.dtype().identity());
        assert_values(&output.to_vec::<E>().unwrap(), &[2048.0, 2049.0, 1.0]);
        let empty = Tensor::from_iter(std::iter::empty::<E>(), &[2, 0, 3]).unwrap();
        assert_eq!(empty.cumsum(1).unwrap().shape(), &[2, 0, 3]);
        assert!(empty.cumsum(1).unwrap().to_vec::<E>().unwrap().is_empty());
    }

    half::<F16>();
    half::<Bf16>();
}

#[test]
fn seeded_reverse_scans_match_exact_dyadic_prefix_jacobian() {
    seeded_columns::<f64>(false);
    seeded_columns::<F16>(false);
    seeded_columns::<Bf16>(false);
    for values in [&[][..], &[0.0][..], &[1.0, -2.0, 0.5, 4.0, 0.0][..]] {
        let seeds: Vec<_> = (0..values.len())
            .map(|index| [0.5, -1.0, 2.0][index % 3])
            .collect();
        seeded::<f64>(values, &seeds, false);
        seeded::<F16>(values, &seeds, false);
        seeded::<Bf16>(values, &seeds, false);
    }
}

#[test]
fn wide_independent_rows_match_the_prefix_jacobian() {
    wide_rows::<f64>(false);
    wide_rows::<F16>(false);
    wide_rows::<Bf16>(false);
    wide_f32(false);
}

#[test]
fn typed_scan_lanes_and_teams_preserve_offsets_tails_and_views() {
    configuration_invariance::<f64>(false);
    configuration_invariance::<F16>(false);
    configuration_invariance::<Bf16>(false);
}

#[test]
fn scalar_signed_zero_and_invalid_axes_follow_the_scan_contract() {
    fn check<E: TestElement>() {
        let input = Tensor::from_iter([E::from_double(-0.0)], &[]).unwrap();
        assert_values(&input.cumsum(0).unwrap().to_vec::<E>().unwrap(), &[-0.0]);
        assert_values(&input.cumprod(-1).unwrap().to_vec::<E>().unwrap(), &[-0.0]);
        assert_eq!(input.cumsum(1).err().unwrap().kind(), ErrorKind::Index);
        let input = input.requires_grad(true).unwrap();
        let seed = Tensor::from_iter([E::from_double(-0.0)], &[]).unwrap();
        input
            .cumsum(0)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();
        assert_values(&input.grad().unwrap().to_vec::<E>().unwrap(), &[-0.0]);
    }

    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}

#[test]
fn overflow_nan_and_subnormal_results_are_classified_and_faults_rejected() {
    fn check<E: TestElement>(maximum: f64, overflow_step: f64, subnormal: f64) {
        let values: Vec<_> = [maximum, overflow_step, -overflow_step, f64::NAN]
            .into_iter()
            .map(E::from_double)
            .collect();
        let actual = Tensor::from_slice(&values)
            .unwrap()
            .cumsum(0)
            .unwrap()
            .to_vec::<E>()
            .unwrap();

        // A half output can overflow while its F32 carry remains finite and recovers.
        let middle = E::from_double(maximum + overflow_step);
        let recovered = if middle.to_double().is_infinite() && maximum == f64::MAX {
            f64::INFINITY
        } else {
            maximum
        };
        assert_values(
            &actual,
            &[maximum, maximum + overflow_step, recovered, f64::NAN],
        );

        let input =
            Tensor::from_slice(&[E::from_double(subnormal), E::from_double(subnormal)]).unwrap();
        assert_values(
            &input.cumsum(0).unwrap().to_vec::<E>().unwrap(),
            &[subnormal, subnormal * 2.0],
        );

        let mut fault = actual.clone();
        fault[0] = E::ZERO;
        assert!(!matches(&fault, &actual));
        assert!(middle.to_double().is_infinite());
    }

    check::<f64>(f64::MAX, f64::MAX, f64::from_bits(1));
    check::<F16>(65504.0, 65504.0, f64::from(F16::from_bits(1).to_f32()));
    check::<Bf16>(
        f64::from(Bf16::from_bits(0x7f7f).to_f32()),
        2.0f64.powi(119),
        f64::from(Bf16::from_bits(1).to_f32()),
    );
}

#[test]
fn integers_and_bool_promote_to_wrapping_i64_and_do_not_track_gradients() {
    let narrow = Tensor::from_slice(&[100i8, 100, 100]).unwrap();
    let sum = narrow.cumsum(0).unwrap();
    assert_eq!(sum.dtype().identity(), I64_DTYPE.identity());
    assert_eq!(sum.to_vec::<i64>().unwrap(), vec![100, 200, 300]);

    let wrapped = Tensor::from_slice(&[i64::MAX, 1])
        .unwrap()
        .cumsum(-1)
        .unwrap();
    assert_eq!(wrapped.to_vec::<i64>().unwrap(), vec![i64::MAX, i64::MIN]);

    let flags = Tensor::from_slice(&[Bool(1), Bool(1), Bool(0), Bool(1)]).unwrap();
    assert_eq!(
        flags.cumsum(0).unwrap().to_vec::<i64>().unwrap(),
        vec![1, 2, 2, 3]
    );

    let wide = Tensor::from_slice(&[u64::MAX, 1])
        .unwrap()
        .cumsum(0)
        .unwrap();
    assert_eq!(wide.to_vec::<i64>().unwrap(), vec![-1, 0]);

    let columns = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    assert_eq!(
        columns.cumsum(0).unwrap().to_vec::<i64>().unwrap(),
        vec![1, 2, 3, 5, 7, 9]
    );

    let empty = Tensor::from_iter(std::iter::empty::<i16>(), &[2, 0]).unwrap();
    assert!(empty.cumsum(1).unwrap().to_vec::<i64>().unwrap().is_empty());
    let scalar = Tensor::from_iter([i16::MIN], &[]).unwrap();
    assert_eq!(
        scalar.cumsum(0).unwrap().to_vec::<i64>().unwrap(),
        vec![i64::from(i16::MIN)]
    );

    assert_eq!(
        scalar.cumsum(1).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Index
    );

    assert_eq!(
        Tensor::from_slice(&[7i32])
            .unwrap()
            .requires_grad(true)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    assert!(!scan_lane_vectorizes(1));
    assert!(!scan_lane_vectorizes(8));
    assert!(!scan_lane_vectorizes(16));
}

#[test]
fn wide_integers_keep_their_width_and_complex_scans_match_the_component_sum() {
    let signed = Tensor::from_slice(&[i128::MAX, 1])
        .unwrap()
        .cumsum(0)
        .unwrap();
    assert_eq!(signed.dtype().identity(), I128_DTYPE.identity());
    assert_eq!(signed.to_vec::<i128>().unwrap(), vec![i128::MAX, i128::MIN]);

    let unsigned = Tensor::from_slice(&[u128::MAX, 1])
        .unwrap()
        .cumsum(0)
        .unwrap();
    assert_eq!(unsigned.dtype().identity(), U128_DTYPE.identity());
    assert_eq!(unsigned.to_vec::<u128>().unwrap(), vec![u128::MAX, 0]);

    let values = [C64::new(1.0, 2.0), C64::new(3.0, -1.0)];
    let sum = Tensor::from_slice(&values).unwrap().cumsum(0).unwrap();
    assert_eq!(
        sum.to_vec::<C64>().unwrap(),
        vec![C64::new(1.0, 2.0), C64::new(4.0, 1.0)]
    );

    let input = Tensor::from_slice(&[
        C128::new(1.0, 0.0),
        C128::new(0.0, 1.0),
        C128::new(-1.0, 0.5),
    ])
    .unwrap()
    .requires_grad(true)
    .unwrap();
    let seeds = [
        C128::new(1.0, 0.0),
        C128::new(0.0, 1.0),
        C128::new(-1.0, 0.5),
    ];

    input
        .cumsum(0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seeds).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = input.grad().unwrap().to_vec::<C128>().unwrap();
    assert_eq!(gradient[2], seeds[2]);
    assert_eq!(gradient[1], seeds[1] + seeds[2]);
    assert_eq!(gradient[0], seeds[0] + seeds[1] + seeds[2]);
}
