//! Compare packed, offset and transposed results and VJPs across the available CPU families.

use crate::dtype::{BF16_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::gradtrack::BackwardOptions;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::tensor::Tensor;
use crate::{BuiltinCpuProvider, Runtime, SliceRange};

pub(in crate::ops) fn check<const MAXIMUM: bool>() {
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
        for workers in [1, 3] {
            let runtime = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            let actual = runtime.enter(results::<MAXIMUM>);

            if let Some(expected) = &baseline {
                assert_eq!(&actual, expected);
            } else {
                baseline = Some(actual);
            }
        }
    }
}

fn results<const MAXIMUM: bool>() -> Vec<u64> {
    let mut results = Vec::new();
    let values: Vec<f64> = (0..32770)
        .map(|index| match index % 11 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::NAN,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            _ => (index % 17) as f64 / 4.0 - 2.0,
        })
        .collect();

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let source = Tensor::from_slice(&values).unwrap().cast(dtype).unwrap();
        let offset = source.slice(0, SliceRange::new(1, 32770)).unwrap();
        let seed = Tensor::from_slice(&vec![3.0f64; 32769])
            .unwrap()
            .cast(dtype)
            .unwrap();

        for left in [
            offset.contiguous().unwrap(),
            offset.clone(),
            offset
                .reshape(&[3, 10923])
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        ] {
            let seed = seed.reshape(left.shape()).unwrap();
            let left = left.requires_grad(true).unwrap();
            let right = Tensor::from_slice(&[0.0f64]).unwrap().cast(dtype).unwrap();

            let output = if MAXIMUM {
                left.maximum(&right)
            } else {
                left.minimum(&right)
            }
            .unwrap();

            results.extend(
                output
                    .cast(&F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits),
            );

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            results.extend(
                left.grad()
                    .unwrap()
                    .cast(&F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits),
            );
        }
    }

    results
}

#[test]
fn extrema_and_seeded_vjp_are_invariant_across_available_isas_and_worker_limits() {
    check::<true>();
}
