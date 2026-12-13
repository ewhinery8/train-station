use crate::Tensor;
use crate::execution::Value;
use crate::tensor::Layout;

const ADD_SPECIAL_PAIRS: &[(u32, u32)] = &[
    (0x8000_0000, 0x8000_0000),
    (1, 0x8000_0000),
    (0x7f80_0000, 0xff80_0000),
    (0xff80_0000, 0x7f80_0000),
    (0x7fc0_0123, 0x7fc0_5678),
    (0x7fc0_5678, 0x7fc0_0123),
    (0xffc0_0123, 0x7f80_5678),
    (0x7f80_5678, 0xffc0_0123),
    (0xff80_0123, 0x7fc0_5678),
    (0x7fc0_5678, 0xff80_0123),
    (0x7fc0_0123, 0x3f80_0000),
    (0x3f80_0000, 0xff80_5678),
    (0x7f80_0000, 0x3f80_0000),
    (0xff80_0000, 0xbf80_0000),
    (0, 0),
    (0, 0x8000_0000),
    (0x8000_0000, 0),
    (1, 1),
    (0x007f_ffff, 1),
    (0x807f_ffff, 0x8000_0001),
    (0x3f80_0000, 0x3380_0000),
    (0x7f7f_ffff, 0x7f7f_ffff),
];

fn add_expected_bits(left: u32, right: u32) -> u32 {
    let nan = |bits| bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0;
    if nan(left) {
        left | 0x0040_0000
    } else if nan(right) {
        right | 0x0040_0000
    } else if left & 0x7fff_ffff == 0x7f80_0000 && left ^ right == 0x8000_0000 {
        0xffc0_0000
    } else {
        (f32::from_bits(left) + f32::from_bits(right)).to_bits()
    }
}

pub(in super::super) fn offset_encoded_view(
    bits: &[u32],
    layout: (&[usize], &[isize]),
    offset: usize,
) -> Tensor {
    encoded_view(bits, layout, (offset, offset))
}

/// `bits` stored from byte `offsets.0` of an allocation, viewed from byte `offsets.1`.
pub(in super::super) fn encoded_view(
    bits: &[u32],
    layout: (&[usize], &[isize]),
    offsets: (usize, usize),
) -> Tensor {
    let (shape, strides) = layout;
    let (data, first) = offsets;
    let mut bytes = vec![0xa5; (data + bits.len() * 4).div_ceil(4) * 4];

    for (index, value) in bits.iter().enumerate() {
        bytes[data + index * 4..data + (index + 1) * 4].copy_from_slice(&value.to_ne_bytes());
    }

    let storage = Tensor::from_iter(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_ne_bytes(*value)),
        &[bytes.len() / 4],
    )
    .unwrap();

    Tensor::from_value(Value::alias_layout(
        storage.value(),
        Layout::with_offset_strides(shape, first, strides, 4).unwrap(),
    ))
}

#[test]
fn transposed_add_tiles_preserve_offsets_boundaries_and_strict_bits() {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, CpuFeatures, Runtime};

    let features = CpuFeatures::detect();
    for (kernel, available, width) in [
        ("add_cpu_scalar", true, 1),
        ("add_cpu_sse", features.sse2(), 4),
        ("add_cpu_avx2", features.avx2() && features.fma(), 8),
        ("add_cpu_avx512", features.avx512f(), 0),
    ] {
        if !available {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(4)
            .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for rows in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64] {
                for columns in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64] {
                    let n = rows * columns;
                    let left_bits: Vec<_> = (0..n).map(|index| ADD_SPECIAL_PAIRS[(index + 1) % ADD_SPECIAL_PAIRS.len()].0).collect();
                    let right_bits: Vec<_> = (0..n).map(|index| ADD_SPECIAL_PAIRS[(index + 1) % ADD_SPECIAL_PAIRS.len()].1).collect();

                    for offset in [0, 1, 4] {
                        let shape = [rows, columns];
                        let strides = [4, (rows * 4) as isize];
                        let left = offset_encoded_view(&left_bits, (&shape, &strides), offset);
                        let right = offset_encoded_view(&right_bits, (&shape, &strides), offset);
                        runtime.clear_selected_paths();
                        let result = left.add(&right).unwrap().to_vec::<f32>().unwrap();
                        assert_eq!(runtime.selected_paths()[0].name, kernel);

                        for row in 0..rows {
                            for column in 0..columns {
                                let at = column * rows + row;
                                assert_eq!(result[row * columns + column].to_bits(),
                                    add_expected_bits(left_bits[at], right_bits[at]),
                                    "{kernel} shape={rows}x{columns} offset={offset} at={row},{column}");
                            }
                        }

                        if width > 1 && rows >= width && columns >= width {
                            assert_eq!(runtime.selected_paths()[0].configuration().name(),
                                if width == 4 { "serial-transpose4x4" } else { "serial-transpose8x8" });
                        }

                        let packed = |bits: &[u32]| {
                            Tensor::from_iter((0..n).map(|index| f32::from_bits(bits[index % columns * rows + index / columns])), &shape).unwrap()
                        };
                        let packed_result = packed(&left_bits).add(&packed(&right_bits)).unwrap().to_vec::<f32>().unwrap();
                        assert_eq!(result.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                            packed_result.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                            "{kernel} packed/strided shape={rows}x{columns} offset={offset}");
                    }
                }
            }
        });
    }
}

#[test]
#[cfg(feature = "parallel")]
fn add_special_bits_cover_live_broadcast_masks_and_pooled_tail() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_FOCUSED_ADD_SPECIAL",
        "ops::shared::tests::add_bits::add_special_bits_cover_live_broadcast_masks_and_pooled_tail",
    ) {
        return;
    }

    use crate::kernel::DispatchMode;
    use crate::runtime::{
        BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, HardwareProfile, Runtime,
    };

    let features = CpuFeatures::detect();

    for (kernel, available) in [
        ("add_cpu_scalar", true),
        ("add_cpu_sse", features.sse2()),
        ("add_cpu_avx2", features.avx2() && features.fma()),
        ("add_cpu_avx512", features.avx512f()),
    ] {
        if !available {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(4)
            .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            add_packed_special_bits(&runtime, kernel);
            add_live_special_bits();
            add_general_special_bits();
        });

        if HardwareProfile::detect().logical_processor_count() < 2 {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(4)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
            .dispatch_mode(DispatchMode::force_schedule(
                (kernel, "1.0.0"),
                ("team2-scalar-cleanup", 2),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let n = 65_536 + 17;
            let pairs: Vec<_> = (0..n)
                .map(|index| ADD_SPECIAL_PAIRS[index % ADD_SPECIAL_PAIRS.len()])
                .collect();

            let left =
                Tensor::from_iter(pairs.iter().map(|pair| f32::from_bits(pair.0)), &[n]).unwrap();
            let right =
                Tensor::from_iter(pairs.iter().map(|pair| f32::from_bits(pair.1)), &[n]).unwrap();

            let result = left.add(&right).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(runtime.selected_paths()[0].workers(), 2);
            assert_eq!(
                result
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                pairs
                    .iter()
                    .map(|&(left, right)| add_expected_bits(left, right))
                    .collect::<Vec<_>>()
            );
        });
    }
}

#[cfg(feature = "parallel")]
fn add_packed_special_bits(runtime: &crate::Runtime, kernel: &str) {
    for length in (0..=33).chain(63..=81).chain(127..=145) {
        for start in 0..ADD_SPECIAL_PAIRS.len() {
            let pairs: Vec<_> = (0..length)
                .map(|index| ADD_SPECIAL_PAIRS[(index + start) % ADD_SPECIAL_PAIRS.len()])
                .collect();

            let left: Vec<_> = pairs.iter().map(|pair| pair.0).collect();
            let right: Vec<_> = pairs.iter().map(|pair| pair.1).collect();

            for offset in [0, 1, 4] {
                let left = offset_encoded_view(&left, (&[length], &[4]), offset);
                let right = offset_encoded_view(&right, (&[length], &[4]), offset);

                runtime.clear_selected_paths();
                let result = left.add(&right).unwrap().to_vec::<f32>().unwrap();
                assert_eq!(runtime.selected_paths()[0].name, kernel);

                assert_eq!(
                    result
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    pairs
                        .iter()
                        .map(|&(left, right)| add_expected_bits(left, right))
                        .collect::<Vec<_>>(),
                    "{kernel} length={length} offset={offset} start={start}"
                );
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn add_live_special_bits() {
    // Padded outer rows with live contiguous inner spans and row broadcast.
    let left_bits: Vec<_> = (0..3 * 23)
        .map(|index| ADD_SPECIAL_PAIRS[index % ADD_SPECIAL_PAIRS.len()].0)
        .collect();
    let right_bits: Vec<_> = ADD_SPECIAL_PAIRS.iter().map(|pair| pair.1).collect();

    for offset in [0, 1, 4] {
        let left = offset_encoded_view(&left_bits, (&[3, 22], &[92, 4]), offset);
        let right = offset_encoded_view(&right_bits, (&[1, 22], &[88, 4]), offset);

        let result = left.add(&right).unwrap().to_vec::<f32>().unwrap();

        for row in 0..3 {
            for column in 0..22 {
                assert_eq!(
                    result[row * 22 + column].to_bits(),
                    add_expected_bits(left_bits[row * 23 + column], right_bits[column])
                );
            }
        }

        for &(scalar, _) in ADD_SPECIAL_PAIRS {
            let result = Tensor::scalar(f32::from_bits(scalar))
                .unwrap()
                .add(&right)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();

            assert_eq!(
                result
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                right_bits
                    .iter()
                    .map(|&right| add_expected_bits(scalar, right))
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[cfg(feature = "parallel")]
fn add_general_special_bits() {
    // Rank-three general cursor and differing operand permutations.
    let left_bits: Vec<_> = (0..24)
        .map(|index| ADD_SPECIAL_PAIRS[index % ADD_SPECIAL_PAIRS.len()].0)
        .collect();
    let right_bits: Vec<_> = (0..24)
        .map(|index| ADD_SPECIAL_PAIRS[index % ADD_SPECIAL_PAIRS.len()].1)
        .collect();
    for offset in [0, 1, 4] {
        let left = offset_encoded_view(&left_bits, (&[2, 3, 4], &[4, 8, 24]), offset);
        let right = offset_encoded_view(&right_bits, (&[2, 3, 4], &[48, 16, 4]), offset);
        let result = left.add(&right).unwrap().to_vec::<f32>().unwrap();

        for outer in 0..2 {
            for middle in 0..3 {
                for inner in 0..4 {
                    let at = (outer * 3 + middle) * 4 + inner;
                    assert_eq!(
                        result[at].to_bits(),
                        add_expected_bits(
                            left_bits[outer + middle * 2 + inner * 6],
                            right_bits[at]
                        )
                    );
                }
            }
        }
    }
}
