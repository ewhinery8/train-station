//! F64 and half cells; the certified F32 rows and sweeps are in the other logaddexp tests.

use crate::{BF16_DTYPE, BackwardOptions, Bf16, F16, F16_DTYPE, Tensor};

#[test]
fn f64_decimal_rows_include_cancellation() {
    // ln(exp(a) + exp(b)), evaluated at 180 decimal digits and rounded to binary64.
    let rows = [
        (0.0, 0.0, 0x3fe6_2e42_fefa_39efu64),
        (
            -std::f64::consts::LN_2,
            -std::f64::consts::LN_2,
            0x3c7a_bc9e_3b39_803f,
        ),
        (-0.25, -1.5, 0x3f5f_9b27_528a_72df),
        (-0.5, -1.0, 0xbf9a_8b90_24a3_f9c2),
        (1.0, -2.0, 0x3ff0_c703_87e0_22b8),
    ];
    let left = rows.map(|row| row.0);
    let right = rows.map(|row| row.1);
    let values = Tensor::from_slice(&left)
        .unwrap()
        .logaddexp(&Tensor::from_slice(&right).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for (value, row) in values.into_iter().zip(rows) {
        assert!(value.to_bits().abs_diff(row.2) <= 4, "{row:?}: {value:?}");
    }
}

#[test]
fn f64_specials_subnormal_and_tail() {
    let left = [
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        f64::MAX,
        0.0,
        f64::from_bits(1),
        -1000.0,
    ];
    let right = [
        f64::NEG_INFINITY,
        f64::INFINITY,
        0.0,
        f64::MAX,
        0.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    let values = Tensor::from_slice(&left)
        .unwrap()
        .logaddexp(&Tensor::from_slice(&right).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    assert_eq!(values[0], f64::NEG_INFINITY);
    assert_eq!(values[1], f64::INFINITY);
    assert!(values[2].is_nan());
    assert_eq!(values[3], f64::MAX);
    assert!((values[4] - std::f64::consts::LN_2).abs() <= f64::EPSILON);
    assert_eq!(values[5].to_bits(), 1);
    assert_eq!(values[6], -1000.0);

    let empty = Tensor::from_slice::<f64>(&[]).unwrap();
    assert_eq!(
        empty
            .logaddexp(&Tensor::from_slice(&[0.0f64]).unwrap())
            .unwrap()
            .numel(),
        0
    );
}

#[test]
fn seeded_vjp_keeps_dtype_and_unbroadcasts_equal_pairs() {
    for dtype in [&crate::F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let left = Tensor::from_slice(&[0.0f64, 0.0, 0.0])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[-0.0f64])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(&[1.0f64, -2.0, 4.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        left.logaddexp(&right)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        for (tensor, expected) in [(&left, vec![0.5, -1.0, 2.0]), (&right, vec![1.5])] {
            let gradient = tensor.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_eq!(
                gradient
                    .cast(&crate::F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn half_specials_and_equal_finite_values() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left =
            Tensor::from_slice(&[0.0f32, f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -100.0])
                .unwrap()
                .cast(dtype)
                .unwrap();

        let result = left.logaddexp(&left).unwrap();
        assert_eq!(result.dtype().identity(), dtype.identity());
        let values = result
            .cast(&crate::F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        let expected = if dtype.identity() == F16_DTYPE.identity() {
            F16::from_f32(std::f32::consts::LN_2).to_f32()
        } else {
            Bf16::from_f32(std::f32::consts::LN_2).to_f32()
        };

        assert_eq!(values[0], expected);
        assert_eq!(values[1], f32::NEG_INFINITY);
        assert_eq!(values[2], f32::INFINITY);
        assert!(values[3].is_nan());
        assert!(values[4].is_finite());
    }
}

#[test]
fn integer_and_bool_superset_matches_f32_conversion() {
    macro_rules! check {
        ($($kind:ty),+) => { $(
            let left = Tensor::from_slice(&[0 as $kind, 1 as $kind, <$kind>::MAX]).unwrap();
            let right = Tensor::from_slice(&[0 as $kind]).unwrap();
            let actual = left.logaddexp(&right).unwrap();
            assert_eq!(actual.dtype().identity(), crate::F32_DTYPE.identity());
            let expected = left.cast(&crate::F32_DTYPE).unwrap().logaddexp(&right.cast(&crate::F32_DTYPE).unwrap()).unwrap();
            assert_eq!(actual.to_vec::<f32>().unwrap(), expected.to_vec::<f32>().unwrap());
            let empty = Tensor::from_slice::<$kind>(&[]).unwrap();
            assert_eq!(empty.logaddexp(&right).unwrap().numel(), 0);
        )+ };
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    let left = Tensor::from_bool_slice(&[false, true]).unwrap();
    let right = Tensor::from_bool_slice(&[false]).unwrap();
    let actual = left.logaddexp(&right).unwrap().to_vec::<f32>().unwrap();
    let expected = left
        .cast(&crate::F32_DTYPE)
        .unwrap()
        .logaddexp(&right.cast(&crate::F32_DTYPE).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(actual, expected);

    let left = Tensor::from_slice(&[0i8]).unwrap();
    let right = Tensor::scalar(256i64).unwrap();
    assert_eq!(
        left.logaddexp(&right).unwrap().to_vec::<f32>().unwrap(),
        [256.0]
    );
}

#[test]
fn mixed_real_pair_and_requested_only_vjp() {
    let left = Tensor::from_slice(&[0.0f64])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&[0.0f32]).unwrap();

    let result = left.logaddexp(&right).unwrap();
    assert_eq!(result.dtype().identity(), crate::F64_DTYPE.identity());

    result
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f64]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(left.grad().unwrap().to_vec::<f64>().unwrap(), [0.5]);
    assert!(right.grad().is_none());
}

#[test]
fn real_forward_is_invariant_across_available_isas_and_strides() {
    use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
    use crate::{BuiltinCpuProvider, Runtime};

    let host = CpuFeatures::detect();
    let mut features = vec![CpuFeatures::none()];

    if host.sse2() {
        features.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        features.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    let mut baseline = None;
    for features in features {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let actual = runtime.enter(|| {
            let mut results = Vec::new();
            for dtype in [&crate::F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
                let left =
                    Tensor::from_slice(&[-0.5f64, -1.0, 0.0, 1.0, 2.0, -2.0, 0.25, -0.25, 4.0])
                        .unwrap()
                        .cast(dtype)
                        .unwrap()
                        .reshape(&[3, 3])
                        .unwrap()
                        .transpose(0, 1)
                        .unwrap();
                let right = Tensor::from_slice(&[1.0f64]).unwrap().cast(dtype).unwrap();
                let strided = left
                    .logaddexp(&right)
                    .unwrap()
                    .cast(&crate::F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                let packed = left
                    .contiguous()
                    .unwrap()
                    .logaddexp(&right)
                    .unwrap()
                    .cast(&crate::F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();

                assert_eq!(
                    strided
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    packed
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );

                results.extend(strided.into_iter().map(f64::to_bits));

                let empty = Tensor::zeros_for(&[0], dtype).unwrap();
                assert_eq!(empty.logaddexp(&right).unwrap().numel(), 0);
            }

            results
        });

        if let Some(expected) = &baseline {
            assert_eq!(&actual, expected);
        } else {
            baseline = Some(actual);
        }
    }
}
