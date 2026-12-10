//! Actual helper configurations and complete composed forward/backward invariance.

use crate::ops::scaled_dot_product_attention::tests::dtyped_tests::{Sample, tensor};
use crate::{
    BackwardOptions, Bf16, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, F16, Runtime,
    SliceRange, Tensor,
};

#[test]
fn every_safe_softmax_and_mask_configuration_preserves_offset_tail_and_exceptional_bits() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for columns in [1, 17, 513, 1025] {
            for dtype in [&crate::F32_DTYPE, &crate::F64_DTYPE] {
                let source = Tensor::from_iter(
                    (0..4 * (columns + 1)).map(|index| (index % 13) as f64 * 0.125 - 0.5),
                    &[4, columns + 1],
                )
                .unwrap()
                .cast(dtype)
                .unwrap()
                .slice(1, SliceRange::new(1, columns + 1))
                .unwrap();

                assert!(
                    crate::kernel::verify_multi_output(
                        &runtime,
                        &super::super::scores::SafeSoftmax,
                        std::slice::from_ref(&source)
                    ) > 0
                );

                let mask = Tensor::from_iter(
                    (0..columns).map(|column| crate::Bool::from_bool(column % 3 != 0)),
                    &[columns],
                )
                .unwrap();

                assert!(
                    crate::kernel::verify_multi_output(
                        &runtime,
                        &super::super::scores::MaskScores(false),
                        &[source.clone(), mask]
                    ) > 0
                );

                assert!(
                    crate::kernel::verify_multi_output(
                        &runtime,
                        &super::super::scores::MaskScores(true),
                        &[source]
                    ) > 0
                );

                for value in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                    let source = Tensor::scalar(value)
                        .unwrap()
                        .cast(dtype)
                        .unwrap()
                        .reshape(&[1, 1])
                        .unwrap()
                        .expand(&[3, columns])
                        .unwrap();

                    assert!(
                        crate::kernel::verify_multi_output(
                            &runtime,
                            &super::super::scores::SafeSoftmax,
                            &[source]
                        ) > 0
                    );
                }
            }
        }
    });
}

fn composed_bits<S: Sample>() {
    let mut expected = None;

    for workers in [1, 2, 4] {
        for features in [
            CpuFeatures::NONE,
            CpuFeatures::ALL.with_avx2(false).with_avx512f(false),
            CpuFeatures::ALL,
        ] {
            let runtime = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let query = tensor::<S>(&[0.25, -0.5, 0.75, 0.125, 1.0, -0.25], &[1, 2, 3])
                    .requires_grad(true)
                    .unwrap();
                let key = Tensor::from_iter(
                    (0..2 * 1025 * 3).map(|index| S::encode((index % 13) as f64 * 0.125 - 0.5)),
                    &[2, 3, 1025],
                )
                .unwrap()
                .transpose(-1, -2)
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let value = Tensor::from_iter(
                    (0..1025 * 5).map(|index| S::encode((index % 17) as f64 * 0.125 - 0.75)),
                    &[1, 1025, 5],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let mask = Tensor::from_iter(
                    (0..1025).map(|index| S::encode((index % 3) as f64 * 0.125 - 0.125)),
                    &[1025],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();

                let output = query
                    .scaled_dot_product_attention_with(
                        &key,
                        &value,
                        Some(&mask),
                        super::super::AttentionOptions::new(),
                    )
                    .unwrap();
                let seed = Tensor::from_iter(
                    (0..20).map(|index| S::encode((index % 7) as f64 * 0.125 - 0.25)),
                    &[2, 2, 5],
                )
                .unwrap();

                let mut bits: Vec<_> = output
                    .to_vec::<S>()
                    .unwrap()
                    .into_iter()
                    .map(S::bits)
                    .collect();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                for operand in [&query, &key, &value, &mask] {
                    bits.extend(
                        operand
                            .grad()
                            .unwrap()
                            .to_vec::<S>()
                            .unwrap()
                            .into_iter()
                            .map(S::bits),
                    );
                }

                bits
            });

            match &expected {
                None => expected = Some(actual),
                Some(expected) => {
                    assert_eq!(&actual, expected, "workers={workers} features={features:?}")
                }
            }
        }
    }
}

#[test]
fn new_cells_keep_complete_forward_and_seeded_gradient_bits_across_feature_and_worker_limits() {
    composed_bits::<f64>();
    composed_bits::<F16>();
    composed_bits::<Bf16>();
}
