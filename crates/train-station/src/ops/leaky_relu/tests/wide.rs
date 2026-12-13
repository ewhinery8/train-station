//! Scalar precision and conversion boundaries for all real floating storage formats.

use crate::dtype::{Bf16, F16};
use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, CpuThreading, Runtime};
use crate::tensor::Tensor;

fn runtimes() -> Vec<Runtime> {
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

    features
        .into_iter()
        .map(|features| {
            Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap()
        })
        .collect()
}

#[test]
fn f64_scalar_precision_reaches_forward_seeded_vjp_and_snapshot() {
    let values = [-2.0f64, -0.0, 0.0, 0.5, -3.0];
    let seeds = [1.5f64, -2.0, 0.25, -3.75, -0.5];

    for runtime in runtimes() {
        runtime.enter(|| {
            for slope in [
                0.0,
                1.0,
                1.0f64.next_up(),
                0.1,
                f64::from(0.1f32),
                -0.1,
                1.0e-300,
                1.0e300,
            ] {
                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let output = input.leaky_relu(slope).unwrap();
                let expected = values.map(|value| if value > 0.0 { value } else { value * slope });

                assert_eq!(
                    output
                        .to_vec::<f64>()
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected.map(f64::to_bits)
                );

                output
                    .backward_with(BackwardOptions {
                        seed: Some(Tensor::from_slice(&seeds).unwrap()),
                        ..Default::default()
                    })
                    .unwrap();

                let expected_gradient: Vec<_> = values
                    .iter()
                    .zip(seeds)
                    .map(|(&value, seed)| (if value > 0.0 { seed } else { seed * slope }).to_bits())
                    .collect();

                assert_eq!(
                    input
                        .grad()
                        .unwrap()
                        .to_vec::<f64>()
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected_gradient
                );

                let mut snapshot = Tensor::from_slice(&values).unwrap();
                snapshot.leaky_relu_(slope).unwrap();
                assert_eq!(
                    snapshot
                        .to_vec::<f64>()
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected.map(f64::to_bits)
                );
            }
        });
    }
}

#[test]
fn f32_and_half_convert_the_scalar_to_float_and_reject_finite_overflow() {
    let slope = 1.0f64.next_up();

    for runtime in runtimes() {
        runtime.enter(|| {
            let input = Tensor::from_slice(&[-2.0f32, 0.5]).unwrap();
            assert_eq!(
                input.leaky_relu(slope).unwrap().to_vec::<f32>().unwrap(),
                [-2.0, 0.5]
            );

            let half = Tensor::from_slice(&[F16::from_f32(-2.0), F16::from_f32(0.5)]).unwrap();
            let bfloat = Tensor::from_slice(&[Bf16::from_f32(-2.0), Bf16::from_f32(0.5)]).unwrap();
            assert_eq!(
                half.leaky_relu(slope).unwrap().to_vec::<F16>().unwrap(),
                half.to_vec::<F16>().unwrap()
            );
            assert_eq!(
                bfloat.leaky_relu(slope).unwrap().to_vec::<Bf16>().unwrap(),
                bfloat.to_vec::<Bf16>().unwrap()
            );

            for value in [f64::from(f32::MAX).next_up(), -1.0e300] {
                for tensor in [&input, &half, &bfloat] {
                    assert_eq!(
                        tensor.leaky_relu(value).err().unwrap().kind(),
                        ErrorKind::Dtype
                    );
                }
            }
        });
    }
}
