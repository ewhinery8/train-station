//! Product zero counts and canonical vector leaf preservation.

pub(super) mod complex_tests;

use crate::gradtrack::BackwardOptions;
use crate::layout::Layout;
use crate::ops::product::tree::{product_loaded, product_row_blocks};
use crate::ops::shared::canonical::BLOCK;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::{RowLeaf, RowSource, read_step};
use crate::ops::shared::simd::{CpuFeatures, Isa};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
fn vector_leaves_preserve_scalar_product_tree_with_overflow_and_strided_tails() {
    for extent in [0, 1, 4, 8, 16, 63, 64, 65, 1023, 1024, 1025, 3073] {
        for seed in [
            1.0001f32,
            -1.0001,
            2.0,
            0.5,
            -0.0,
            f32::from_bits(1),
            f32::NAN,
        ] {
            let values: Vec<f32> = (0..extent * 3 + 4)
                .map(|index| seed * (1.0 + ((index * 13 % 31) as f32 - 15.0) / 2048.0))
                .collect();

            for layout in [
                Layout::with_offset_strides(&[3, extent], 4, &[(extent * 4) as isize, 4], 4)
                    .unwrap(),
                Layout::with_offset_strides(&[3, extent], 4, &[4, 12], 4).unwrap(),
                Layout::with_offset_strides(&[3, extent], extent * 4, &[0, -4], 4).unwrap(),
                Layout::with_offset_strides(&[3, extent], 4, &[4, 0], 4).unwrap(),
            ] {
                let plan = Reduction::prepare(layout.shape(), &ReduceOptions::new(vec![1], false))
                    .unwrap();
                let source = RowSource {
                    ptr: values.as_ptr().cast(),
                    layout: &layout,
                    plan: &plan,
                };

                for row in 0..plan.output_count() {
                    let expected =
                        product_loaded(extent, (1, 0), |step| read_step(&source, row, step));

                    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
                        if isa.is_some_and(|isa| !isa.host_available()) {
                            continue;
                        }
                        let leaf = RowLeaf::new(source, row, isa);
                        let actual = product_row_blocks(&leaf, (0, extent.div_ceil(BLOCK)));

                        if expected.is_nan() {
                            assert!(actual.is_nan());
                        } else {
                            assert_eq!(actual.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn product_zero_counts() {
    let input = Tensor::from_slice(&[2.0f32, 0.0, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    input.product().unwrap().backward().unwrap();
    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.0, 24.0, 0.0, 0.0]
    );

    let many = Tensor::from_slice(&[0.0f32, 2.0, 0.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    many.product().unwrap().backward().unwrap();
    assert_eq!(
        many.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.0, 0.0, 0.0, 0.0]
    );

    let none = Tensor::from_slice(&[2.0f32, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    none.product().unwrap().backward().unwrap();
    assert_eq!(
        none.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![12.0, 8.0, 6.0]
    );

    let empty = Tensor::zeros(&[0, 3]).unwrap().product().unwrap();
    assert_eq!(empty.to_vec::<f32>().unwrap(), vec![1.0]);
}

const PRODUCT_EXTENTS: &[usize] = &[1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];

fn feature_runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut requested = vec![CpuFeatures::none()];

    if host.sse2() {
        requested.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        requested.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    if host.avx512f() {
        requested.push(CpuFeatures::none().with_sse2(true).with_avx512f(true));
    }

    requested
        .into_iter()
        .map(|features| {
            Runtime::builder()
                .install(BuiltinCpuProvider)
                .expect("builtin")
                .cpu_features(features)
                .build()
                .expect("runtime")
        })
        .collect()
}

fn product_row(extent: usize, zeros: usize) -> Vec<f32> {
    let mut values: Vec<f32> = (0..extent)
        .map(|index| if index % 2 == 0 { 1.5 } else { -0.5 })
        .collect();

    for slot in 0..zeros.min(extent) {
        let index = extent / 2 + slot;
        if index < extent {
            values[index] = if slot == 0 { 0.0 } else { -0.0 };
        }
    }

    values
}

#[allow(clippy::too_many_arguments)] // Runtime plus the row, axes, and seed.
fn product_bits(
    runtime: &Runtime,
    values: &[f32],
    shape: &[usize],
    dims: &[isize],
    seed: &[f32],
) -> Vec<u32> {
    runtime.enter(|| {
        let input = Tensor::from_iter(values.iter().copied(), shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let cotangent = if dims.is_empty() {
            Tensor::scalar(seed[0]).unwrap()
        } else {
            Tensor::from_slice(seed).unwrap()
        };

        input
            .product_dims(&ReduceOptions::new(dims.to_vec(), false))
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(cotangent),
                retain: false,
            })
            .unwrap();

        input
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
}

#[test]
fn product_vjps_match_across_feature_sets() {
    let runtimes = feature_runtimes();
    for &extent in PRODUCT_EXTENTS {
        for zeros in [0usize, 1, 2] {
            let values = product_row(extent, zeros);
            let expected = product_bits(&runtimes[0], &values, &[extent], &[], &[-1.5]);

            for runtime in runtimes.iter().skip(1) {
                assert_eq!(
                    product_bits(runtime, &values, &[extent], &[], &[-1.5]),
                    expected
                );
            }
        }

        let rows = [product_row(extent, 0), product_row(extent, 1)].concat();
        let expected = product_bits(&runtimes[0], &rows, &[2, extent], &[1], &[0.5, 2.0]);
        for runtime in runtimes.iter().skip(1) {
            assert_eq!(
                product_bits(runtime, &rows, &[2, extent], &[1], &[0.5, 2.0]),
                expected
            );
        }

        let strided = product_row(extent * 3, 0);
        let expected = product_bits(
            &runtimes[0],
            &strided,
            &[extent, 3],
            &[0],
            &[1.0, -1.0, 0.25],
        );

        for runtime in runtimes.iter().skip(1) {
            assert_eq!(
                product_bits(runtime, &strided, &[extent, 3], &[0], &[1.0, -1.0, 0.25]),
                expected
            );
        }
    }

    let finite = [2.0f32, 3.0, 4.0];
    let expected = [-18.0f32, -12.0, -9.0].map(f32::to_bits);

    assert_eq!(
        product_bits(&runtimes[0], &finite, &[3], &[], &[-1.5]),
        expected
    );
}
