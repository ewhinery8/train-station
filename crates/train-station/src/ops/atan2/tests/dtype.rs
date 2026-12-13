//! Real dtype, promotion and seeded-gradient contracts through the public operation.

use crate::{BF16_DTYPE, BackwardOptions, Bf16, Dtype, F16, F16_DTYPE, Tensor};

#[test]
fn f64_quadrants_specials_and_tail() {
    let y = [
        0.0f64,
        -0.0,
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(1),
    ];
    let x = [1.0f64, 1.0, -1.0, -1.0, 0.0, 0.0, f64::INFINITY, 1.0, 1.0];

    let values = Tensor::from_slice(&y)
        .unwrap()
        .atan2(&Tensor::from_slice(&x).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for ((value, y), x) in values.into_iter().zip(y).zip(x) {
        let expected = y.atan2(x);
        if expected.is_nan() {
            assert!(value.is_nan());
        } else {
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }

    let empty = Tensor::from_slice::<f64>(&[]).unwrap();
    assert_eq!(
        empty
            .atan2(&Tensor::from_slice(&[1.0f64]).unwrap())
            .unwrap()
            .numel(),
        0
    );
}

#[test]
fn seeded_vjp_keeps_primal_dtype_and_unbroadcasts() {
    for dtype in [&crate::F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let y = Tensor::from_slice(&[1.0f64, 1.0, 1.0])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let x = Tensor::from_slice(&[1.0f64])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(&[1.0f64, -2.0, 4.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        y.atan2(&x)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let dy = y.grad().unwrap();
        let dx = x.grad().unwrap();
        assert_eq!(dy.dtype().identity(), dtype.identity());
        assert_eq!(dx.dtype().identity(), dtype.identity());
        assert_eq!(
            dy.cast(&crate::F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [0.5, -1.0, 2.0]
        );
        assert_eq!(
            dx.cast(&crate::F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [-1.5]
        );
    }
}

#[test]
fn half_quadrants_and_specials() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let y = Tensor::from_slice(&[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NAN, 1.0])
            .unwrap()
            .cast(dtype)
            .unwrap();
        let x = Tensor::from_slice(&[-1.0f32, 1.0, 1.0, 1.0, f32::INFINITY, 1.0, 0.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        let result = y.atan2(&x).unwrap();
        let values = result
            .cast(&crate::F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let rounded = |value: f32| round_half(dtype, value);

        assert_eq!(values[0], rounded(std::f32::consts::PI));
        assert_eq!(values[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(values[2], rounded(std::f32::consts::FRAC_PI_4));
        assert_eq!(values[3], -values[2]);
        assert_eq!(values[4], values[2]);
        assert!(values[5].is_nan());
        assert_eq!(values[6], rounded(std::f32::consts::FRAC_PI_2));
    }
}

fn round_half(dtype: &Dtype, value: f32) -> f32 {
    if dtype.identity() == F16_DTYPE.identity() {
        F16::from_f32(value).to_f32()
    } else {
        Bf16::from_f32(value).to_f32()
    }
}

#[test]
fn all_integer_widths_and_bool_promote_to_f32() {
    macro_rules! check {
        ($($kind:ty),+) => { $(
            let y = Tensor::from_slice(&[0 as $kind, 1 as $kind, <$kind>::MAX]).unwrap();
            let x = Tensor::from_slice(&[1 as $kind]).unwrap();
            let actual = y.atan2(&x).unwrap();
            assert_eq!(actual.dtype().identity(), crate::F32_DTYPE.identity());
            let expected = y.cast(&crate::F32_DTYPE).unwrap().atan2(&x.cast(&crate::F32_DTYPE).unwrap()).unwrap();
            assert_eq!(actual.to_vec::<f32>().unwrap(), expected.to_vec::<f32>().unwrap());
            let empty = Tensor::from_slice::<$kind>(&[]).unwrap();
            assert_eq!(empty.atan2(&x).unwrap().numel(), 0);
        )+ };
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    let values = Tensor::from_bool_slice(&[false, true])
        .unwrap()
        .atan2(&Tensor::from_bool_slice(&[true]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(values, [0.0, std::f32::consts::FRAC_PI_4]);

    let y = Tensor::from_slice(&[1i8]).unwrap();
    let x = Tensor::scalar(256i64).unwrap();
    let promoted = y.atan2(&x).unwrap().to_vec::<f32>().unwrap();
    assert!((promoted[0] - 1.0f32.atan2(256.0)).abs() <= f32::EPSILON);
}

#[test]
fn mixed_real_operands_promote_and_unrequested_gradient_is_absent() {
    let y = Tensor::from_slice(&[1.0f64])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let x = Tensor::from_slice(&[1.0f32]).unwrap();

    let result = y.atan2(&x).unwrap();
    assert_eq!(result.dtype().identity(), crate::F64_DTYPE.identity());

    result
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[1.0f64]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(y.grad().unwrap().to_vec::<f64>().unwrap(), [0.5]);
    assert!(x.grad().is_none());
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
                    .atan2(&right)
                    .unwrap()
                    .cast(&crate::F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                let packed = left
                    .contiguous()
                    .unwrap()
                    .atan2(&right)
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
                assert_eq!(empty.atan2(&right).unwrap().numel(), 0);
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

#[test]
fn requested_slots_match_the_joint_partials() {
    for dtype in [
        &crate::F32_DTYPE,
        &crate::F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
    ] {
        let both = atan2_slots(dtype, [true, true]);
        assert_eq!(atan2_slots(dtype, [true, false])[0], both[0]);
        assert_eq!(atan2_slots(dtype, [false, true])[1], both[1]);
    }
}

fn atan2_slots(dtype: &Dtype, demand: [bool; 2]) -> [Option<Vec<u64>>; 2] {
    let y = Tensor::from_slice(&[1.0f64, -2.0, 0.0, 4.0])
        .unwrap()
        .cast(dtype)
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .requires_grad(demand[0])
        .unwrap();
    let x = Tensor::from_slice(&[1.0f64, 0.5])
        .unwrap()
        .cast(dtype)
        .unwrap()
        .requires_grad(demand[1])
        .unwrap();
    let seed = Tensor::from_slice(&[1.0f64, -2.0, 0.5, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .cast(dtype)
        .unwrap();

    y.atan2(&x)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    [y, x].map(|input| {
        input.grad().map(|gradient| {
            gradient
                .cast(&crate::F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect()
        })
    })
}
