//! Packed max-sum reuse, live row addressing and saved-output invariance.

use crate::ops::{
    cross_entropy::row::{ClassRows, packed_isa},
    cross_entropy::{CrossEntropy, CrossEntropyOptions, LossReduction},
    shared::canonical::maxsum::canonical_max_sum,
    shared::simd::Isa,
};
use crate::runtime::CpuExecutionOptions;
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, Runtime, SliceRange, Tensor};

#[test]
fn packed_normalizers_preserve_scalar_bits_at_every_vector_and_block_edge() {
    for count in [
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1000, 1023, 1024, 1025, 2049,
    ] {
        for offset in 0..16 {
            let values: Vec<_> = (0..count + offset)
                .map(|index| ((index * 7919 % 65521) as f32 - 32760.0) / 4096.0)
                .collect();
            let layout = Layout::with_offset_strides(&[count], offset * 4, &[4], 4).unwrap();
            let row = ClassRows::new(values.as_ptr().cast(), &layout).row(0);
            let expected = canonical_max_sum(count, |index| values[offset + index]);

            for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
                if !Isa::optional_available(isa) {
                    continue;
                }
                // The live packed row, then the copy a strided row takes.
                for actual in [row.normalizer(isa, isa), row.normalizer(None, isa)] {
                    assert_eq!(
                        actual.max.to_bits(),
                        expected.max.to_bits(),
                        "{count}/{offset}/{isa:?}"
                    );
                    assert_eq!(
                        actual.sum.to_bits(),
                        expected.sum.to_bits(),
                        "{count}/{offset}/{isa:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn zero_and_nonfinite_block_maxima_keep_scalar_payloads_and_order() {
    for value in [
        0.0,
        -0.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::from_bits(0x7fc1_2345),
        f32::from_bits(0xffc5_4321),
    ] {
        for position in [0, 3, 7, 15, 63, 64, 1023, 1024, 2048] {
            let mut values = vec![-1.0f32; 2049];
            values[position] = value;
            if value == f32::NEG_INFINITY {
                values[..1024].fill(value);
            }
            let layout = Layout::from_shape(&[values.len()], 4).unwrap();
            let row = ClassRows::new(values.as_ptr().cast(), &layout).row(0);
            let expected = canonical_max_sum(values.len(), |index| values[index]);

            for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
                if !isa.host_available() {
                    continue;
                }
                let host = Some(isa);
                for actual in [row.normalizer(host, host), row.normalizer(None, host)] {
                    assert_eq!(actual.max.to_bits(), expected.max.to_bits());
                    assert_eq!(actual.sum.to_bits(), expected.sum.to_bits());
                }
            }
        }
    }
}

#[test]
fn class_rows_follow_signed_repeated_and_spatial_strides_without_packing() {
    let values: Vec<_> = (0..30).map(|index| index as f32).collect();
    for (shape, offset, strides, expected) in [
        ([2, 3, 2], 80, [-48, -16, 4], [20, 21, 8, 9]),
        ([2, 3, 2], 0, [48, 0, 4], [0, 1, 12, 13]),
        ([2, 3, 2], 4, [48, 4, 12], [1, 4, 13, 16]),
    ] {
        let layout = Layout::with_offset_strides(&shape, offset, &strides, 4).unwrap();

        for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
            assert_eq!(
                packed_isa(&layout, Some(isa)),
                (strides[1] == 4).then_some(isa)
            );
        }

        let source = ClassRows::new(values.as_ptr().cast(), &layout);
        for (row, first) in expected.into_iter().enumerate() {
            for class in 0..3 {
                let index = (first as isize + strides[1] / 4 * class as isize) as usize;
                assert_eq!(source.row(row).get(class), values[index]);
            }
        }
    }
}

#[test]
fn packed_offset_broadcast_and_spatial_rows_preserve_both_outputs_in_every_configuration() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for classes in [
            1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1000, 1023, 1024, 1025, 4097,
        ] {
            let stored = Tensor::from_iter(
                (0..8 * (classes + 1)).map(|index| (index % 97) as f32 * 0.0625 - 2.0),
                &[8, classes + 1],
            )
            .unwrap();
            let offset = stored.slice(1, SliceRange::new(1, classes + 1)).unwrap();
            let packed = offset.contiguous().unwrap();
            let broadcast = packed
                .select(0, 0)
                .unwrap()
                .unsqueeze(0)
                .unwrap()
                .expand(&[8, classes])
                .unwrap();
            let spatial = packed
                .reshape(&[2, 4, classes])
                .unwrap()
                .transpose(1, 2)
                .unwrap();

            for input in [packed, offset, broadcast, spatial] {
                let target_shape: &[usize] = if input.rank() == 3 { &[2, 4] } else { &[8] };
                let target = Tensor::from_iter(
                    [0, -100, classes as i64 - 1, 0, -100, 0, 0, 0],
                    target_shape,
                )
                .unwrap();
                for smoothing in [0.0, 0.2, 1.0] {
                    for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean]
                    {
                        let operation = CrossEntropy(
                            CrossEntropyOptions::new()
                                .with_reduction(reduction)
                                .with_label_smoothing(smoothing),
                        );
                        assert!(
                            crate::kernel::verify_multi_output(
                                &runtime,
                                &operation,
                                &[input.clone(), target.clone()],
                            ) > 0
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn exceptional_and_empty_rows_preserve_losses_and_saved_statistics_in_every_configuration() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let values: Vec<_> = [
            f32::from_bits(0x7fc1_2345),
            f32::from_bits(0xffc5_4321),
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::MAX,
        ]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 65))
        .collect();

        for (shape, indices) in [
            ([8, 65], vec![0i64, -100, 0, -100, 0, 0, 0, 0]),
            ([0, 65], vec![]),
            ([8, 0], vec![-100; 8]),
        ] {
            let count = shape.iter().product();
            let input = Tensor::from_iter(values[..count].iter().copied(), &shape).unwrap();
            let target = Tensor::from_slice(&indices).unwrap();

            for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
                for smoothing in [0.0, 0.2, 1.0] {
                    let operation = CrossEntropy(
                        CrossEntropyOptions::new()
                            .with_reduction(reduction)
                            .with_label_smoothing(smoothing),
                    );
                    assert!(
                        crate::kernel::verify_multi_output(
                            &runtime,
                            &operation,
                            &[input.clone(), target.clone()],
                        ) > 0
                    );
                }
            }
        }
    });
}
