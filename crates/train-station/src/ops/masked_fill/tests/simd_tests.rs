use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::ops::masked_fill::MaskedFillValue;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::tests::test_support::{flags, forced, pattern, teams};
use crate::{SliceRange, Tensor};

fn bytes<T: Element>(values: &[T]) -> &[u8] {
    // SAFETY: callers use initialized padding-free built-in encodings.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn density_cases<T: Element + Into<MaskedFillValue>>(edges: &[T], fill: T) {
    let len = 131_109;
    let stored: Vec<T> = (0..len + 2).map(|i| edges[i % edges.len()]).collect();

    for (kernel, isa) in [
        ("masked_fill_cpu_sse", Isa::Sse),
        ("masked_fill_cpu_avx2", Isa::Avx2),
    ] {
        if !isa.host_available() {
            continue;
        }
        for percent in [0, 25, 50, 75, 100] {
            let mask = pattern(len, percent);
            let expected: Vec<T> = stored[1..len + 1]
                .iter()
                .zip(&mask)
                .map(|(&value, &keep)| if keep { fill } else { value })
                .collect();

            for (schedule, workers) in teams() {
                let runtime = forced(kernel, schedule, workers);

                runtime.enter(|| {
                    let source = Tensor::from_slice(&stored)
                        .unwrap()
                        .slice(0, SliceRange::new(1, len + 1))
                        .unwrap();
                    let mut output = source.clone();
                    let mask = flags(&[&[false][..], &mask, &[false]].concat(), &[len + 2])
                        .slice(0, SliceRange::new(1, len + 1))
                        .unwrap();

                    output.masked_fill_(&mask, fill).unwrap();

                    assert_eq!(
                        bytes(&output.to_vec::<T>().unwrap()),
                        bytes(&expected),
                        "{kernel} {percent}% {schedule}"
                    );
                    assert_eq!(
                        bytes(&source.to_vec::<T>().unwrap()),
                        bytes(&stored[1..len + 1])
                    );
                });

                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == kernel && path.workers() == workers)
                );
            }
        }
    }
}

#[test]
fn blends_preserve_all_dtype_bits_across_densities_offsets_and_teams() {
    density_cases(
        &[
            0.0f32,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x7fc12345),
            f32::INFINITY,
        ],
        -0.0,
    );
    density_cases(
        &[
            0.0f64,
            -0.0,
            f64::from_bits(1),
            f64::from_bits(0x7ff8123456789abc),
            f64::NEG_INFINITY,
        ],
        1.0 + f64::EPSILON,
    );
    density_cases(
        &[
            F16::from_bits(1),
            F16::from_bits(0x8000),
            F16::from_bits(0x7e55),
        ],
        F16::from_bits(0x8000),
    );
    density_cases(
        &[
            Bf16::from_bits(1),
            Bf16::from_bits(0x8000),
            Bf16::from_bits(0x7fc5),
        ],
        Bf16::from_bits(0x8000),
    );
    density_cases(
        &[
            C64::new(-0.0, f32::NAN),
            C64::new(f32::INFINITY, f32::from_bits(1)),
        ],
        C64::new(-0.0, 2.0),
    );
    density_cases(
        &[
            C128::new(-0.0, f64::NAN),
            C128::new(f64::INFINITY, f64::from_bits(1)),
        ],
        C128::new(-0.0, 2.0),
    );
    density_cases(&[Bool(0), Bool(1)], Bool(1));
    macro_rules! integers {
        ($($kind:ty),+) => {$(density_cases(&[<$kind>::MIN, 0, <$kind>::MAX], <$kind>::MAX);)+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn blend_boundaries<const ISA: u8>() {
    use crate::ops::masked_fill::kernels::cpu::FillOperands;
    use crate::ops::shared::index_lines::Run;

    for width in [1, 2, 4, 8, 16] {
        let lanes = if ISA == 2 { 32 / width } else { 16 / width };
        for len in 0..2 * lanes + 2 {
            for mask_bits in 0..256 {
                for mask_step in [0, 1] {
                    let mask: Vec<u8> = (0..len + 2)
                        .map(|i| {
                            if mask_bits & (1 << (i % 8)) == 0 {
                                0
                            } else {
                                [1, 2, 128, 255][i % 4]
                            }
                        })
                        .collect();
                    let target: Vec<u8> = (0..len * width + 1).map(|i| (i * 71) as u8).collect();
                    let mut output = vec![0xa5; (len + 2) * width + 2];
                    let value = std::array::from_fn(|i| (i * 19 + 7) as u8);
                    let pointers = FillOperands {
                        target: target.as_ptr(),
                        mask: mask.as_ptr(),
                        output: output.as_mut_ptr().wrapping_add(1),
                        value,
                        width,
                    };
                    let run = Run {
                        offsets: [1, 1],
                        len,
                    };

                    // SAFETY: the test detects the ISA; arrays cover all complete groups.
                    let used = unsafe {
                        crate::ops::masked_fill::kernels::simd::blend::<ISA>(
                            pointers,
                            (&run, [width as isize, mask_step]),
                            1,
                        )
                    };

                    let expected: Vec<u8> = (0..used)
                        .flat_map(|i| {
                            if mask[1 + i * mask_step as usize] != 0 {
                                &value[..width]
                            } else {
                                &target[1 + i * width..1 + (i + 1) * width]
                            }
                        })
                        .copied()
                        .collect();

                    assert_eq!(&output[1 + width..1 + width + used * width], expected);
                    assert!(output[..1 + width].iter().all(|&byte| byte == 0xa5));
                    assert!(
                        output[1 + width + used * width..]
                            .iter()
                            .all(|&byte| byte == 0xa5)
                    );
                    assert!(len - used < lanes);
                }
            }
        }
    }
}

#[test]
fn every_byte_mask_tail_and_broadcast_blends_with_unaligned_bases() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            blend_boundaries::<1>();
        }
        if Isa::Avx2.host_available() {
            blend_boundaries::<2>();
        }
    }
}

#[test]
fn broadcast_rows_and_scalar_masks_use_the_same_blend_bits() {
    for (kernel, isa) in [
        ("masked_fill_cpu_sse", Isa::Sse),
        ("masked_fill_cpu_avx2", Isa::Avx2),
    ] {
        if !isa.host_available() {
            continue;
        }
        let runtime = forced(kernel, "serial-scalar-cleanup", 1);
        runtime.enter(|| {
            let values: Vec<f64> = (0..99).map(|i| f64::from_bits(i as u64)).collect();

            for mask in [
                flags(&[true, false, true], &[3, 1]),
                flags(&[true], &[]),
                flags(&[false], &[]),
            ] {
                let mut output = Tensor::from_iter(values.iter().copied(), &[3, 33]).unwrap();
                let selected: Vec<bool> = if mask.numel() == 3 {
                    (0..99).map(|i| i / 33 != 1).collect()
                } else {
                    vec![mask.to_vec::<Bool>().unwrap()[0].0 != 0; 99]
                };

                output.masked_fill_(&mask, -0.0f64).unwrap();
                let expected: Vec<f64> = values
                    .iter()
                    .zip(selected)
                    .map(|(&value, keep)| if keep { -0.0 } else { value })
                    .collect();

                assert_eq!(bytes(&output.to_vec::<f64>().unwrap()), bytes(&expected));
            }
        });
    }
}

#[test]
fn pitched_reversed_rows_keep_mask_and_target_steps_independent() {
    use crate::IndexSpec;

    for (kernel, isa) in [
        ("masked_fill_cpu_sse", Isa::Sse),
        ("masked_fill_cpu_avx2", Isa::Avx2),
    ] {
        if !isa.host_available() {
            continue;
        }
        let runtime = forced(kernel, "serial-scalar-cleanup", 1);
        runtime.enter(|| {
            let reverse = [
                IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                },
                IndexSpec::Ellipsis,
            ];
            let mut output = Tensor::from_iter(0..117i64, &[3, 39])
                .unwrap()
                .slice(1, SliceRange::new(1, 38))
                .unwrap()
                .index(&reverse)
                .unwrap();
            let mask = flags(&pattern(120, 25), &[3, 40])
                .slice(1, SliceRange::new(2, 39))
                .unwrap()
                .index(&reverse)
                .unwrap();

            let logical = output.to_vec::<i64>().unwrap();
            let mask_values = mask.to_vec::<Bool>().unwrap();
            let expected: Vec<i64> = logical
                .iter()
                .zip(mask_values)
                .map(|(&value, keep)| if keep.0 != 0 { i64::MIN } else { value })
                .collect();

            output.masked_fill_(&mask, i64::MIN).unwrap();
            assert_eq!(output.to_vec::<i64>().unwrap(), expected);
        });

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == kernel)
        );
    }
}
