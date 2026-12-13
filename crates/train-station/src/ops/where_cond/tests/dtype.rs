//! Exact encoded selection across every builtin width and each available dispatch path.

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16, NumericKind};
use crate::execution::Value;
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::{BuiltinCpuProvider, IndexSpec, Runtime, SliceRange, Tensor};

pub(in super::super) fn bytes(tensor: &Tensor) -> Vec<u8> {
    assert!(tensor.layout().is_contiguous());
    let lease = Value::realize(tensor.value()).unwrap();
    let length = tensor.numel() * tensor.dtype().width();

    if length == 0 {
        return Vec::new();
    }

    // SAFETY: the contiguous logical span is initialized, including any view offset.
    unsafe {
        std::slice::from_raw_parts(lease.as_ptr().add(tensor.layout().byte_offset()), length)
            .to_vec()
    }
}

fn assert_values<E: Element>(actual: &Tensor, expected: &[E]) {
    assert_eq!(actual.dtype().identity(), E::descriptor().identity());
    assert_eq!(
        bytes(actual),
        bytes(&Tensor::from_slice(expected).unwrap()),
        "selection bits differ"
    );
}

fn dense<E: Element>(values: [E; 5]) {
    for count in [0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 67] {
        for start in [0, 1] {
            let taken: Vec<_> = (0..count + start).map(|index| values[index % 5]).collect();
            let other: Vec<_> = (0..count + start)
                .map(|index| values[(index + 2) % 5])
                .collect();
            let mask: Vec<_> = (0..count + start)
                .map(|index| Bool(u8::from(index % 3 == 0)))
                .collect();

            let expected: Vec<_> = taken[start..]
                .iter()
                .zip(&other[start..])
                .zip(&mask[start..])
                .map(|((&left, &right), flag)| if flag.0 != 0 { left } else { right })
                .collect();

            let taken = Tensor::from_slice(&taken)
                .unwrap()
                .slice(0, SliceRange::new(start, count + start))
                .unwrap();
            let other = Tensor::from_slice(&other)
                .unwrap()
                .slice(0, SliceRange::new(start, count + start))
                .unwrap();
            let mask = Tensor::from_slice(&mask)
                .unwrap()
                .slice(0, SliceRange::new(start, count + start))
                .unwrap();

            assert_values(&taken.where_cond(&mask, &other).unwrap(), &expected);
        }
    }
}

fn strided<E: Element>(values: [E; 5]) {
    let base: Vec<_> = (0..7).map(|index| values[index % 5]).collect();
    let taken = Tensor::from_slice(&base)
        .unwrap()
        .slice(0, SliceRange::new(1, 7))
        .unwrap()
        .reshape(&[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let condition = Tensor::from_iter((0..6).map(|index| Bool((index % 2) as u8)), &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let other = Tensor::from_iter(values[2..].iter().copied(), &[3, 1]).unwrap();
    let expected: Vec<_> = (0..3)
        .flat_map(|row| {
            (0..2).map(move |column| {
                let index = column * 3 + row;
                if index % 2 != 0 {
                    values[(index + 1) % 5]
                } else {
                    values[row + 2]
                }
            })
        })
        .collect();

    assert_values(&taken.where_cond(&condition, &other).unwrap(), &expected);

    let condition = Tensor::from_iter([Bool(1)], &[]).unwrap();
    let scalar = Tensor::from_iter([values[0]], &[]).unwrap();
    assert_values(
        &scalar.where_cond(&condition, &scalar).unwrap(),
        &values[..1],
    );
    let empty = Tensor::zeros_for(&[0, 2], E::descriptor()).unwrap();
    assert_eq!(
        empty.where_cond(&condition, &scalar).unwrap().shape(),
        &[0, 2]
    );

    let reversed = Tensor::from_slice(&values)
        .unwrap()
        .index(&[IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        }])
        .unwrap();
    let expected: Vec<_> = values.into_iter().rev().collect();
    assert_values(
        &reversed.where_cond(&condition, &scalar).unwrap(),
        &expected,
    );
}

fn encodings<E: Element>(values: [E; 5]) {
    dense(values);
    strided(values);
}

#[test]
fn all_seventeen_dtypes_preserve_extreme_and_nonfinite_encodings_on_each_isa() {
    for (isa, name) in [
        (None, "where_cond_cpu_scalar"),
        (Some(Isa::Sse), "where_cond_cpu_sse"),
        (Some(Isa::Avx2), "where_cond_cpu_avx2"),
        (Some(Isa::Avx512), "where_cond_cpu_avx512"),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .unwrap();

        runtime.enter(|| {
            encodings([Bool(0), Bool(1), Bool(0), Bool(1), Bool(1)]);
            encodings([i8::MIN, i8::MAX, 0, -1, 1]);
            encodings([u8::MIN, u8::MAX, 0, 1, 128]);
            encodings([i16::MIN, i16::MAX, 0, -1, 1]);
            encodings([u16::MIN, u16::MAX, 0, 1, 1 << 15]);
            encodings([i32::MIN, i32::MAX, 0, -1, 1]);
            encodings([u32::MIN, u32::MAX, 0, 1, 1 << 31]);
            encodings([i64::MIN, i64::MAX, 0, -1, 1]);
            encodings([u64::MIN, u64::MAX, 0, 1, 1 << 63]);
            encodings([i128::MIN, i128::MAX, 0, -1, 1]);
            encodings([u128::MIN, u128::MAX, 0, 1, 1 << 127]);
            encodings([0, 1 << 31, 1, 0x7f80_1234, 0x7f80_0000].map(f32::from_bits));
            encodings(
                [0, 1 << 63, 1, 0x7ff0_0000_0000_1234, 0x7ff0_0000_0000_0000].map(f64::from_bits),
            );
            encodings([F16(0), F16(0x8000), F16(1), F16(0x7d01), F16(0x7c00)]);
            encodings([Bf16(0), Bf16(0x8000), Bf16(1), Bf16(0x7f81), Bf16(0x7f80)]);
            encodings(
                [0, 1 << 31, 1, 0x7f80_1234, 0x7f80_0000]
                    .map(|word| C64::new(f32::from_bits(word), f32::from_bits(word ^ (1 << 31)))),
            );
            encodings(
                [0, 1 << 63, 1, 0x7ff0_0000_0000_1234, 0x7ff0_0000_0000_0000]
                    .map(|word| C128::new(f64::from_bits(word), f64::from_bits(word ^ (1 << 63)))),
            );
        });
    }
}

#[test]
fn mixed_branches_promote_without_promoting_the_bool_condition() {
    for (left, right, expected) in [
        (NumericKind::Bool, NumericKind::I8, NumericKind::I8),
        (NumericKind::I8, NumericKind::U8, NumericKind::I16),
        (NumericKind::I64, NumericKind::F16, NumericKind::F16),
        (NumericKind::F16, NumericKind::Bf16, NumericKind::F32),
        (NumericKind::F32, NumericKind::F64, NumericKind::F64),
        (NumericKind::F64, NumericKind::C64, NumericKind::C128),
    ] {
        for (left, right) in [(left, right), (right, left)] {
            let taken_values = if left == NumericKind::Bool {
                [1u8, 0]
            } else {
                [1u8, 2]
            };
            let other_values = if right == NumericKind::Bool {
                [0u8, 1]
            } else {
                [3u8, 4]
            };

            let taken = Tensor::from_slice(&taken_values)
                .unwrap()
                .cast(left.dtype())
                .unwrap();
            let other = Tensor::from_slice(&other_values)
                .unwrap()
                .cast(right.dtype())
                .unwrap();

            let mask = Tensor::from_bool_slice(&[true, false]).unwrap();
            let actual = taken.where_cond(&mask, &other).unwrap();

            assert_eq!(actual.dtype().identity(), expected.dtype().identity());
            let expected =
                Tensor::from_slice(&[1u8, if right == NumericKind::Bool { 1 } else { 4 }])
                    .unwrap()
                    .cast(expected.dtype())
                    .unwrap();

            assert_eq!(bytes(&actual), bytes(&expected));
        }
    }

    let taken = Tensor::from_slice(&[1.0f32, -0.0]).unwrap();
    let other = Tensor::from_iter([1.0f64 + f64::EPSILON], &[]).unwrap();
    let mask = Tensor::from_bool_slice(&[false, true]).unwrap();
    assert_values(&taken.where_cond(&mask, &other).unwrap(), &[1.0f32, -0.0]);

    let nan = Tensor::from_iter([f64::from_bits(0xfff0_0246_8000_0000)], &[]).unwrap();
    assert_values(
        &taken.where_cond(&mask, &nan).unwrap(),
        &[f32::from_bits(0xffc0_1234), -0.0],
    );

    let complex = Tensor::from_iter([C128::new(2.0, 3.0)], &[]).unwrap();
    assert_values(
        &taken.where_cond(&mask, &complex).unwrap(),
        &[C64::new(2.0, 3.0), C64::new(-0.0, 0.0)],
    );
}

#[test]
fn integer_and_bool_results_remain_nondifferentiable() {
    let condition = Tensor::from_bool_slice(&[true, false]).unwrap();
    for kind in NumericKind::ALL {
        if kind.dtype().caps().is_differentiable() {
            continue;
        }

        let taken = Tensor::from_slice(&[0u8, 1])
            .unwrap()
            .cast(kind.dtype())
            .unwrap();
        let other = Tensor::from_slice(&[1u8, 0])
            .unwrap()
            .cast(kind.dtype())
            .unwrap();

        let output = taken.where_cond(&condition, &other).unwrap();

        assert!(output.track().is_none());
        assert_eq!(
            output.requires_grad(true).map(|_| ()).unwrap_err().kind(),
            crate::ErrorKind::Dtype
        );
    }
}

#[test]
fn mixed_wide_unsigned_branches_follow_the_native_rank_and_float_rules() {
    let condition = Tensor::from_bool_slice(&[true, false]).unwrap();
    for kind in [NumericKind::U16, NumericKind::U32, NumericKind::U64] {
        let taken = Tensor::from_slice(&[1u8, 2])
            .unwrap()
            .cast(kind.dtype())
            .unwrap();
        let integer = Tensor::from_slice(&[3i32, 4]).unwrap();

        assert_eq!(
            taken
                .where_cond(&condition, &integer)
                .map(|_| ())
                .unwrap_err()
                .kind(),
            crate::ErrorKind::Dtype
        );

        let scalar = Tensor::from_iter([4i32], &[]).unwrap();
        let selected = taken.where_cond(&condition, &scalar).unwrap();
        assert_eq!(selected.dtype().identity(), kind.dtype().identity());

        let expected = Tensor::from_slice(&[1u8, 4])
            .unwrap()
            .cast(kind.dtype())
            .unwrap();
        assert_eq!(bytes(&selected), bytes(&expected));

        assert_values(
            &taken
                .where_cond(&condition, &Tensor::from_slice(&[3.0f64, 4.0]).unwrap())
                .unwrap(),
            &[1.0f64, 4.0],
        );
    }
}

#[test]
fn team_partitions_keep_exact_bytes_for_every_dtype() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let hardware = probe.cpu_hardware();
    let cores = hardware
        .physical_core_count()
        .unwrap_or(hardware.logical_processor_count());
    let limit = probe
        .cpu_executor()
        .client_worker_limit(probe.cpu_client())
        .min(cores as usize);

    for workers in [1, 2, 4] {
        if workers > limit {
            continue;
        }

        let configuration = match workers {
            1 => "serial-scalar-cleanup",
            2 => "team2-scalar-cleanup",
            _ => "team4-scalar-cleanup",
        };

        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_trace_limit(128)
            .dispatch_mode(DispatchMode::force_schedule(
                ("where_cond_cpu_scalar", "1.0.0"),
                (configuration, workers as u32),
            ))
            .build()
            .unwrap();

        runtime.enter(|| {
            for kind in NumericKind::ALL {
                let count = 262147;
                let taken = Tensor::from_iter((0..count).map(|index| (index % 2) as u8), &[count])
                    .unwrap()
                    .cast(kind.dtype())
                    .unwrap();
                let other =
                    Tensor::from_iter((0..count).map(|index| ((index + 1) % 2) as u8), &[count])
                        .unwrap()
                        .cast(kind.dtype())
                        .unwrap();
                let mask =
                    Tensor::from_iter((0..count).map(|index| Bool((index % 2) as u8)), &[count])
                        .unwrap();

                let actual = taken.where_cond(&mask, &other).unwrap();
                let expected = Tensor::from_iter(std::iter::repeat_n(1u8, count), &[count])
                    .unwrap()
                    .cast(kind.dtype())
                    .unwrap();

                assert_eq!(bytes(&actual), bytes(&expected));
            }
        });

        assert!(
            runtime.selected_paths().iter().any(
                |path| path.name == "where_cond_cpu_scalar" && path.workers() == workers as u32
            )
        );
    }
}

#[test]
#[should_panic(expected = "selection bits differ")]
fn exact_checker_rejects_a_low_bit_fault_above_float_precision() {
    let value = (1u128 << 100) | 7;
    let taken = Tensor::from_slice(&[value]).unwrap();
    let other = Tensor::from_slice(&[0u128]).unwrap();
    let mask = Tensor::from_bool_slice(&[true]).unwrap();

    let mut actual = taken
        .where_cond(&mask, &other)
        .unwrap()
        .to_vec::<u128>()
        .unwrap();
    actual[0] ^= 1;

    assert_values(&Tensor::from_slice(&actual).unwrap(), &[value]);
}

#[test]
#[should_panic(expected = "selection bits differ")]
fn exact_checker_rejects_a_swapped_branch() {
    let taken = Tensor::from_slice(&[u64::MAX, 0]).unwrap();
    let other = Tensor::from_slice(&[0u64, u64::MAX]).unwrap();
    let corrupted_mask = Tensor::from_bool_slice(&[false, true]).unwrap();

    assert_values(
        &taken.where_cond(&corrupted_mask, &other).unwrap(),
        &[u64::MAX; 2],
    );
}
