use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{VECTOR_BLOCKS, copy, selected, with_native_packing};
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::runtime::CpuFeatures;
use crate::{BuiltinCpuProvider, ConvOptions, ConvPadding, Runtime, Tensor};

/// Vector blocks the native copies of this test's thread have moved.
fn vector_blocks() -> usize {
    VECTOR_BLOCKS.with(Cell::get)
}

#[test]
fn native_selection_respects_feature_permission_and_restores_after_nested_unwind() {
    assert!(!selected(CpuFeatures::ALL));
    with_native_packing(|| {
        assert!(!selected(CpuFeatures::NONE));
        assert_eq!(selected(CpuFeatures::ALL), CpuFeatures::detect().avx2());
        assert!(
            catch_unwind(AssertUnwindSafe(|| with_native_packing(|| panic!(
                "nested pack"
            ))))
            .is_err()
        );
        assert_eq!(selected(CpuFeatures::ALL), CpuFeatures::detect().avx2());
    });
    assert!(!selected(CpuFeatures::ALL));
}

fn qualify_raw<T: Copy + Eq + std::fmt::Debug>(source: &[T], guard: T) {
    for stride in [-2isize, -1, 0, 1, 2] {
        for count in 0..20 {
            for origin in [40, 41] {
                let mut output = vec![guard; count + 2];
                // SAFETY: source has 100 elements and this run remains within
                // indices2..80; destination's guarded interior is exclusive.
                assert!(unsafe {
                    copy(
                        source.as_ptr().add(origin).cast(),
                        output.as_mut_ptr().add(1),
                        (count, stride * size_of::<T>() as isize),
                    )
                });

                assert_eq!(output[0], guard);
                assert_eq!(output[count + 1], guard);

                let expected: Vec<_> = (0..count)
                    .map(|index| source[(origin as isize + index as isize * stride) as usize])
                    .collect();
                assert_eq!(&output[1..=count], expected);
            }
        }
    }
}

#[test]
fn native_raw_copy_keeps_every_bit_for_offsets_strides_zeroes_nans_and_tails() {
    if !CpuFeatures::detect().avx2() {
        return;
    }

    let source32: Vec<_> = [
        0u32, 0x80000000, 1, 0x807fffff, 0x7fc12345, 0xff812345, 0x7f800000,
    ]
    .into_iter()
    .cycle()
    .take(100)
    .collect();
    let source64: Vec<_> = [
        0u64,
        1 << 63,
        1,
        0x800fffffffffffff,
        0x7ff8123456789abc,
        0xfff0000000000001,
        0x7ff0000000000000,
    ]
    .into_iter()
    .cycle()
    .take(100)
    .collect();

    qualify_raw(&source32, 0xdeadbeef);
    qualify_raw(&source64, 0xdeadbeef01234567);

    let mut output = [0x1234u16; 2];
    // SAFETY: unsupported-width refusal must access neither pointer.
    assert!(!unsafe { copy(std::ptr::null(), output.as_mut_ptr(), (1, 2)) });
    assert_eq!(output, [0x1234; 2]);
    assert!(vector_blocks() > 0);
}

fn runtime(kernel: (&str, &str), configuration: &str, features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_features(features)
        .dispatch_mode(DispatchMode::force_schedule(kernel, (configuration, 1)))
        .build()
        .unwrap()
}

fn bits(tensor: Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The AVX-512 tiles run the per-tile drivers, whose panels the native copies fill. The AVX2
/// tile's whole-product driver (`drive_avx2`) feeds its tiles without the per-tile packer, so
/// native selection leaves an AVX2 product's path unchanged.
#[test]
fn native_matmul_pack_matches_incumbent_after_each_changed_input_repack() {
    let host = CpuFeatures::detect();
    let (kernel, configuration, native) = if Isa::Avx512.host_available() && host.avx2() {
        ("matmul_cpu_avx512", "serial-mnk-avx512-14x32-packed", true)
    } else if Isa::Avx2.host_available() {
        ("matmul_cpu_avx2", "serial-mnk-avx2-6x16-packed", false)
    } else {
        return;
    };

    let runtime = runtime((kernel, "1.0.0"), configuration, host);
    runtime.enter(|| {
        let mut previous = None;
        for revision in [0, 1] {
            let left = Tensor::from_iter(
                (0..64 * 65).map(|index| ((index + revision) % 17) as f32 / 16.0),
                &[64, 65],
            )
            .unwrap();
            let right = Tensor::from_iter(
                (0..65 * 67).map(|index| ((index + revision) % 13) as f32 / 8.0 - 0.5),
                &[65, 67],
            )
            .unwrap();

            let expected = bits(left.matmul(&right).unwrap());
            let before = vector_blocks();
            let observed = with_native_packing(|| bits(left.matmul(&right).unwrap()));

            assert_eq!(observed, expected);
            assert_eq!(vector_blocks() > before, native);
            // Each revision's operands reach the product: nothing is served from the last call.
            assert_ne!(previous.replace(observed), Some(expected));
        }
    });
}

#[test]
fn native_conv_weight_pack_matches_incumbent_in_both_layouts_after_repack() {
    if !Isa::Avx2.host_available() {
        return;
    }

    let features = CpuFeatures::detect();
    let runtime = runtime(("conv2d_cpu_avx2", "1.0.0"), "conv-serial-avx2", features);
    runtime.enter(|| {
        for channels_last in [false, true] {
            for revision in [0, 1] {
                let input = Tensor::from_iter(
                    (0..4 * 8 * 9).map(|index| ((index + revision) % 17) as f32 / 16.0),
                    if channels_last {
                        &[1, 8, 9, 4]
                    } else {
                        &[1, 4, 8, 9]
                    },
                )
                .unwrap();
                let input = if channels_last {
                    input.permute(&[0, 3, 1, 2]).unwrap()
                } else {
                    input
                };

                let weight = Tensor::from_iter(
                    (0..19 * 4 * 3 * 3).map(|index| ((index + revision) % 13) as f32 / 8.0 - 0.5),
                    &[19, 4, 3, 3],
                )
                .unwrap();

                let options = || ConvOptions::new().with_padding(ConvPadding::Zeros([1, 1]));
                let expected = bits(input.conv2d(&weight, None, options()).unwrap());
                let before = vector_blocks();
                let observed =
                    with_native_packing(|| bits(input.conv2d(&weight, None, options()).unwrap()));

                assert_eq!(observed, expected);
                assert!(vector_blocks() > before);
            }
        }
    });
}
