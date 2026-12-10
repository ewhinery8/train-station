use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::ops::masked_select::blocks::BLOCK;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::tests::test_support::{flags, forced, pattern, teams};
use crate::{SliceRange, Tensor};

#[test]
fn scatter_backward_executes_compaction_only_with_the_owning_runtime_avx2_mask() {
    use crate::{BackwardOptions, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, Runtime};

    let host = CpuFeatures::detect();
    let ambient = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for features in [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(host.sse2()),
        CpuFeatures::none().with_avx2(host.avx2()),
    ] {
        let runtime = Runtime::builder()
            .fusion(false)
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let (target, source, seed, expected) = runtime.enter(|| {
            let length = 37;
            let mask: Vec<Bool> = (0..length + 2)
                .map(|index| Bool(u8::from(index % 3 != 0)))
                .collect();
            let seeds: Vec<f32> = (0..length + 2)
                .map(|index| index as f32 * 0.25 - 2.0)
                .collect();
            let mut expected: Vec<u32> = mask[1..length + 1]
                .iter()
                .zip(&seeds[1..length + 1])
                .filter_map(|(keep, value)| (keep.0 != 0).then_some(value.to_bits()))
                .collect();
            let source = Tensor::zeros(&[expected.len() + 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            expected.resize(source.numel(), 0);
            let mut target = Tensor::zeros(&[length]).unwrap();
            let mask = Tensor::from_slice(&mask)
                .unwrap()
                .slice(0, SliceRange::new(1, length + 1))
                .unwrap();
            target.masked_scatter_(&mask, &source).unwrap();
            target.to_vec::<f32>().unwrap();
            let seed = Tensor::from_slice(&seeds)
                .unwrap()
                .slice(0, SliceRange::new(1, length + 1))
                .unwrap();

            (target, source, seed, expected)
        });

        crate::ops::masked_select::kernels::simd::take_executed_compactions();
        ambient.enter(|| {
            target
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap()
        });

        let executed = crate::ops::masked_select::kernels::simd::take_executed_compactions();
        assert_eq!(
            executed > 0,
            cfg!(any(target_arch = "x86", target_arch = "x86_64")) && runtime.cpu_features().avx2(),
            "{features:?}"
        );

        assert_eq!(
            source
                .grad()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

fn bytes<T: Element>(values: &[T]) -> &[u8] {
    // SAFETY: callers use initialized padding-free built-in encodings.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn density_cases<T: Element>(edges: &[T]) {
    let len = 4 * BLOCK + 37;
    let stored: Vec<T> = (0..len + 2).map(|i| edges[i % edges.len()]).collect();

    for percent in [0, 25, 50, 75, 100] {
        let mask = pattern(len, percent);
        let expected: Vec<T> = stored[1..len + 1]
            .iter()
            .zip(&mask)
            .filter_map(|(&value, &keep)| keep.then_some(value))
            .collect();

        for (schedule, workers) in teams() {
            // The catalog exposes only the serial schedule for an empty output.
            if percent == 0 && workers != 1 {
                continue;
            }
            let runtime = forced("masked_select_cpu_avx2", schedule, workers);

            runtime.enter(|| {
                let source = Tensor::from_slice(&stored)
                    .unwrap()
                    .slice(0, SliceRange::new(1, len + 1))
                    .unwrap();
                let mask = flags(&[&[false][..], &mask, &[false]].concat(), &[len + 2])
                    .slice(0, SliceRange::new(1, len + 1))
                    .unwrap();
                let output = source
                    .masked_select(&mask)
                    .and_then(|output| output.to_vec::<T>())
                    .unwrap_or_else(|error| {
                        panic!(
                            "{percent}% {schedule} {}: {error}",
                            std::any::type_name::<T>()
                        )
                    });
                assert_eq!(bytes(&output), bytes(&expected), "{percent}% {schedule}");
            });

            // Empty outputs do not execute a kernel.
            if percent != 0 {
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "masked_select_cpu_avx2"
                            && path.workers() == workers)
                );
            }
        }
    }
}

#[test]
fn avx2_density_order_offsets_and_teams_preserve_every_dtype_encoding() {
    if !Isa::Avx2.host_available() {
        return;
    }
    density_cases(&[
        0.0f32,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x7fc12345),
        f32::INFINITY,
    ]);
    density_cases(&[
        0.0f64,
        -0.0,
        f64::from_bits(1),
        f64::from_bits(0x7ff8123456789abc),
        f64::NEG_INFINITY,
    ]);
    density_cases(&[
        F16::from_bits(1),
        F16::from_bits(0x8000),
        F16::from_bits(0x7e55),
    ]);
    density_cases(&[
        Bf16::from_bits(1),
        Bf16::from_bits(0x8000),
        Bf16::from_bits(0x7fc5),
    ]);
    density_cases(&[
        C64::new(-0.0, f32::NAN),
        C64::new(f32::INFINITY, f32::from_bits(1)),
    ]);
    density_cases(&[
        C128::new(-0.0, f64::NAN),
        C128::new(f64::INFINITY, f64::from_bits(1)),
    ]);
    density_cases(&[Bool(0), Bool(1)]);

    macro_rules! integers {
        ($($kind:ty),+) => {$(density_cases(&[<$kind>::MIN, 0, <$kind>::MAX]);)+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn every_shuffle_mask_and_tail_stays_inside_the_claimed_output() {
    use crate::ops::masked_select::kernels::cpu::Operands;
    use crate::ops::shared::index_lines::Run;

    if !Isa::Avx2.host_available() {
        return;
    }

    for width in [1, 2, 4, 8, 16] {
        let lanes = if width < 4 { 8 } else { 32 / width };
        for len in 0..2 * lanes + 2 {
            for mask_bits in 0..256 {
                let mask: Vec<u8> = (0..len + 1)
                    .map(|i| {
                        if i > 0 && mask_bits & (1 << ((i - 1) % lanes)) != 0 {
                            [1, 2, 128, 255][i % 4]
                        } else {
                            0
                        }
                    })
                    .collect();
                let source: Vec<u8> = (0..len * width + 1).map(|i| (i * 71) as u8).collect();
                let quota = mask[1..].iter().filter(|&&byte| byte != 0).count();
                let mut output = vec![0xa5u8; quota * width + 2];
                let operands = Operands {
                    mask: mask.as_ptr(),
                    source: source.as_ptr(),
                    output: output.as_mut_ptr().wrapping_add(1),
                    width,
                };
                let run = Run {
                    offsets: [1, 1],
                    len,
                };

                // SAFETY: AVX2 is detected; arrays cover the run and exact quota.
                let (used, filled) = unsafe {
                    crate::ops::masked_select::kernels::simd::compact(
                        (operands, 0),
                        &run,
                        (0, quota),
                    )
                };

                let expected: Vec<u8> = (0..used)
                    .filter(|&i| mask[i + 1] != 0)
                    .flat_map(|i| source[1 + i * width..1 + (i + 1) * width].iter().copied())
                    .collect();

                assert_eq!(filled * width, expected.len());
                assert_eq!(&output[1..1 + filled * width], expected);
                assert!(
                    output[1 + filled * width..]
                        .iter()
                        .all(|&byte| byte == 0xa5)
                );
                assert_eq!(output[0], 0xa5);
                assert!(len - used < lanes || filled == quota);
            }
        }
    }
}

#[test]
fn vector_quota_mismatches_are_rejected_without_cross_block_writes() {
    use crate::ops::masked_select::kernels::cpu::{Geometry, Operands, compact_blocks_with};
    use crate::ops::shared::index_lines::FirstFailure;

    if !Isa::Avx2.host_available() {
        return;
    }

    let mask = [1u8, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0];
    let source: Vec<u32> = (0..mask.len() as u32).collect();
    let actual = mask.iter().filter(|&&byte| byte != 0).count();

    for quota in [0, 1, actual - 1, actual, actual + 1] {
        let geometry = Geometry {
            shape: &[17],
            strides: [&[1], &[4]],
            bases: [0, 0],
            positions: 17,
            counts: &[quota as u32],
        };
        let mut output = vec![0xdeadbeefu32; quota + 1];
        let operands = Operands {
            mask: mask.as_ptr(),
            source: source.as_ptr().cast(),
            output: output.as_mut_ptr().cast(),
            width: 4,
        };
        let failure = FirstFailure::new();

        // SAFETY: live arrays cover the run, and the output covers the claimed quota.
        unsafe { compact_blocks_with::<true>(&geometry, (operands, (0, 1), &failure)) };

        assert_eq!(failure.get().is_none(), quota == actual);
        assert_eq!(output[quota], 0xdeadbeef);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn expand_scatters_compact_values_and_stops_before_an_over_quota_group() {
    if !Isa::Avx2.host_available() {
        return;
    }

    for width in [1usize, 2, 4, 8, 16] {
        let lanes = if width < 4 { 8 } else { 32 / width };
        let len = lanes * 2 + 3;

        let mask: Vec<u8> = (0..len)
            .map(|index| {
                if index % 3 == 0 {
                    0
                } else {
                    1 + (index % 7) as u8
                }
            })
            .collect();
        let selected = mask.iter().filter(|&&byte| byte != 0).count();
        let source: Vec<u8> = (0..selected * width)
            .map(|index| (index * 13 + 3) as u8)
            .collect();
        let mut output = vec![0xa5u8; len * width + 1];
        let buffers = super::super::expand::Expand {
            mask: mask.as_ptr(),
            source: source.as_ptr(),
            output: output.as_mut_ptr(),
            width,
        };

        // SAFETY: AVX2 is present; the arrays cover the run and the exact selected quota.
        let (used, filled) = unsafe { super::super::expand::expand(buffers, selected, len) };

        let mut expected = vec![0u8; used * width];
        let mut slot = 0usize;

        for (index, &keep) in mask[..used].iter().enumerate() {
            if keep != 0 {
                let from = slot * width..(slot + 1) * width;
                let to = index * width..(index + 1) * width;
                expected[to].copy_from_slice(&source[from]);
                slot += 1;
            }
        }

        assert_eq!(slot, filled, "width {width}");
        assert_eq!(
            &output[..used * width],
            expected.as_slice(),
            "width {width}"
        );
        assert!(output[used * width..].iter().all(|&byte| byte == 0xa5));

        let first = mask[..lanes].iter().filter(|&&byte| byte != 0).count();
        if first > 0 {
            let mut blocked = vec![0xa5u8; lanes * width];
            let blocked_buffers = super::super::expand::Expand {
                output: blocked.as_mut_ptr(),
                ..buffers
            };
            // SAFETY: same spans; the quota is one selection short of the first group.
            let (stopped, wrote) =
                unsafe { super::super::expand::expand(blocked_buffers, first - 1, lanes) };
            assert_eq!((stopped, wrote), (0, 0), "width {width}");
            assert!(blocked.iter().all(|&byte| byte == 0xa5));
        }
    }
}

#[test]
fn pitched_reversed_rows_keep_logical_order_through_vector_and_scalar_tails() {
    use crate::IndexSpec;

    if !Isa::Avx2.host_available() {
        return;
    }

    let runtime = forced("masked_select_cpu_avx2", "serial-scalar-cleanup", 1);
    runtime.enter(|| {
        let reverse = [
            IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            },
            IndexSpec::Ellipsis,
        ];
        let source = Tensor::from_iter(0..117i64, &[3, 39])
            .unwrap()
            .slice(1, SliceRange::new(1, 38))
            .unwrap()
            .index(&reverse)
            .unwrap();
        let mask = flags(&pattern(120, 75), &[3, 40])
            .slice(1, SliceRange::new(2, 39))
            .unwrap()
            .index(&reverse)
            .unwrap();

        let logical = source.to_vec::<i64>().unwrap();
        let mask_values = mask.to_vec::<Bool>().unwrap();
        let expected: Vec<i64> = logical
            .iter()
            .zip(mask_values)
            .filter_map(|(&value, keep)| (keep.0 != 0).then_some(value))
            .collect();

        assert_eq!(
            source
                .masked_select(&mask)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            expected
        );
    });

    assert!(
        runtime
            .selected_paths()
            .iter()
            .any(|path| path.name == "masked_select_cpu_avx2")
    );
}
