use crate::Tensor;
use crate::ops::shared::tests::add_bits::{encoded_view, offset_encoded_view};

/// Signed zeros, subnormals, infinities, quiet and signaling NaNs of both signs with distinct
/// payloads, the default NaN, and two ordinary values: 196 ordered pairs.
const MUL_SPECIAL: [u32; 14] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0001,
    0xffc0_0002,
    0x7f80_0001,
    0xff80_0002,
    0x7fc0_0000,
    0xffc0_0000,
    0x3fc0_0000,
    0xc040_0000,
];

fn mul_special_pairs() -> Vec<(u32, u32)> {
    MUL_SPECIAL
        .iter()
        .flat_map(|&left| MUL_SPECIAL.iter().map(move |&right| (left, right)))
        .collect()
}

/// The literal rule: the first NaN input in logical order, quieted; zero times infinity is the
/// default NaN; everything else is the one IEEE product.
fn mul_expected_bits(left: u32, right: u32) -> u32 {
    let nan = |bits| bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0;
    let infinite = |bits| bits & 0x7fff_ffff == 0x7f80_0000;
    let zero = |bits| bits & 0x7fff_ffff == 0;
    if nan(left) {
        left | 0x0040_0000
    } else if nan(right) {
        right | 0x0040_0000
    } else if (infinite(left) && zero(right)) || (zero(left) && infinite(right)) {
        0xffc0_0000
    } else {
        (f32::from_bits(left) * f32::from_bits(right)).to_bits()
    }
}

fn product_bits(left: &Tensor, right: &Tensor) -> Vec<u32> {
    left.mul(right)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Placement {
    Contiguous,
    Spread,
    Reversed,
}

/// A rank-one view whose logical elements are `logical`, stored contiguous, at stride two, or
/// back to front, starting `offset` bytes into the allocation.
fn placed(logical: &[u32], placement: Placement, offset: usize) -> Tensor {
    let n = logical.len();
    match placement {
        Placement::Contiguous => offset_encoded_view(logical, (&[n], &[4]), offset),
        Placement::Spread => {
            let mut storage = vec![0x7fc0_dead; 2 * n];
            for (index, &value) in logical.iter().enumerate() {
                storage[2 * index] = value;
            }

            offset_encoded_view(&storage, (&[n], &[8]), offset)
        }
        Placement::Reversed => {
            let reversed: Vec<_> = logical.iter().rev().copied().collect();
            encoded_view(
                &reversed,
                (&[n], &[-4]),
                (offset, offset + n.saturating_sub(1) * 4),
            )
        }
    }
}

fn mul_kernels() -> Vec<&'static str> {
    use crate::runtime::CpuFeatures;
    let features = CpuFeatures::detect();
    [
        ("mul_cpu_scalar", true),
        ("mul_cpu_sse", features.sse2()),
        ("mul_cpu_avx2", features.avx2() && features.fma()),
        ("mul_cpu_avx512", features.avx512f()),
    ]
    .into_iter()
    .filter_map(|(kernel, available)| available.then_some(kernel))
    .collect()
}

fn forced_mul_runtime(kernel: &str) -> crate::Runtime {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn mul_nan_bits_follow_logical_order_for_every_pair_width_offset_and_placement() {
    let pairs = mul_special_pairs();
    assert_eq!(pairs.len(), 196);

    for kernel in mul_kernels() {
        let runtime = forced_mul_runtime(kernel);
        runtime.enter(|| {
            for length in (0..=17).chain(31..=33).chain([196, 197, 211]) {
                for start in 0..pairs.len() {
                    let window: Vec<_> = (0..length)
                        .map(|index| pairs[(index + start) % pairs.len()])
                        .collect();
                    let left: Vec<_> = window.iter().map(|pair| pair.0).collect();
                    let right: Vec<_> = window.iter().map(|pair| pair.1).collect();
                    let expected: Vec<_> = window
                        .iter()
                        .map(|&(left, right)| mul_expected_bits(left, right))
                        .collect();

                    for (left_at, right_at) in [
                        (Placement::Contiguous, Placement::Contiguous),
                        (Placement::Spread, Placement::Contiguous),
                        (Placement::Contiguous, Placement::Reversed),
                        (Placement::Reversed, Placement::Spread),
                    ] {
                        // Exhaustive start/offset only on the packed pair; one offset elsewhere.
                        let offsets: &[usize] = if matches!(
                            (left_at, right_at),
                            (Placement::Contiguous, Placement::Contiguous)
                        ) {
                            &[0, 1, 4]
                        } else if start % 7 == 0 {
                            &[0, 1]
                        } else {
                            continue;
                        };

                        for &offset in offsets {
                            runtime.clear_selected_paths();
                            let x = placed(&left, left_at, offset);
                            let y = placed(&right, right_at, offset);

                            assert_eq!(
                                product_bits(&x, &y),
                                expected,
                                "{kernel} length={length} start={start} offset={offset} \
                                 {left_at:?}/{right_at:?}"
                            );
                            if length > 0 {
                                assert_eq!(runtime.selected_paths()[0].name, kernel);
                            }
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn mul_nan_bits_cover_splat_row_broadcast_transposed_and_general_layouts() {
    for kernel in mul_kernels() {
        let runtime = forced_mul_runtime(kernel);
        runtime.enter(|| {
            let specials: Vec<_> = MUL_SPECIAL.to_vec();

            // Scalar splat on either side: the scalar is the first or the second operand.
            for length in (1..=17).chain(31..=33) {
                let vector_bits: Vec<_> = (0..length)
                    .map(|index| MUL_SPECIAL[(index * 5 + 3) % MUL_SPECIAL.len()])
                    .collect();

                for offset in [0, 1] {
                    let vector = placed(&vector_bits, Placement::Contiguous, offset);

                    for &scalar in &specials {
                        let splat = Tensor::scalar(f32::from_bits(scalar)).unwrap();
                        assert_eq!(
                            product_bits(&splat, &vector),
                            vector_bits
                                .iter()
                                .map(|&bits| mul_expected_bits(scalar, bits))
                                .collect::<Vec<_>>(),
                            "{kernel} scalar-left length={length} offset={offset} {scalar:#x}"
                        );

                        assert_eq!(
                            product_bits(&vector, &splat),
                            vector_bits
                                .iter()
                                .map(|&bits| mul_expected_bits(bits, scalar))
                                .collect::<Vec<_>>(),
                            "{kernel} scalar-right length={length} offset={offset} {scalar:#x}"
                        );
                    }
                }
            }

            // Row broadcast over padded outer rows and a transposed matrix, either side.
            for columns in [1usize, 3, 4, 5, 8, 9, 16, 17, 22] {
                let rows = 3;
                let row_bits: Vec<_> = (0..columns)
                    .map(|index| MUL_SPECIAL[(index * 3 + 1) % MUL_SPECIAL.len()])
                    .collect();

                let matrix_bits: Vec<_> = (0..rows * (columns + 1))
                    .map(|index| MUL_SPECIAL[(index * 7 + index / 5) % MUL_SPECIAL.len()])
                    .collect();

                for offset in [0, 1, 4] {
                    let matrix = offset_encoded_view(
                        &matrix_bits,
                        (&[rows, columns], &[(columns as isize + 1) * 4, 4]),
                        offset,
                    );
                    let row = offset_encoded_view(&row_bits, (&[1, columns], &[0, 4]), offset);
                    let at = |row_index: usize, column: usize| {
                        matrix_bits[row_index * (columns + 1) + column]
                    };

                    let matrix_first: Vec<_> = (0..rows)
                        .flat_map(|row_index| (0..columns).map(move |column| (row_index, column)))
                        .map(|(row_index, column)| {
                            mul_expected_bits(at(row_index, column), row_bits[column])
                        })
                        .collect();
                    let row_first: Vec<_> = (0..rows)
                        .flat_map(|row_index| (0..columns).map(move |column| (row_index, column)))
                        .map(|(row_index, column)| {
                            mul_expected_bits(row_bits[column], at(row_index, column))
                        })
                        .collect();

                    assert_eq!(
                        product_bits(&matrix, &row),
                        matrix_first,
                        "{kernel} matrix*row columns={columns} offset={offset}"
                    );
                    assert_eq!(
                        product_bits(&row, &matrix),
                        row_first,
                        "{kernel} row*matrix columns={columns} offset={offset}"
                    );
                }
            }

            // Transposed matrices against packed ones: neither operand walks like the output.
            for rows in [1usize, 2, 3, 4, 5, 8, 9, 17] {
                for columns in [1usize, 2, 3, 4, 5, 8, 9, 17] {
                    let n = rows * columns;
                    let left_bits: Vec<_> = (0..n)
                        .map(|index| MUL_SPECIAL[(index * 3 + 2) % MUL_SPECIAL.len()])
                        .collect();
                    let right_bits: Vec<_> = (0..n)
                        .map(|index| MUL_SPECIAL[(index * 5 + index / 14) % MUL_SPECIAL.len()])
                        .collect();

                    for offset in [0, 4] {
                        let strides = [4, (rows * 4) as isize];
                        let left =
                            offset_encoded_view(&left_bits, (&[rows, columns], &strides), offset);
                        let packed = Tensor::from_iter(
                            (0..n).map(|index| f32::from_bits(right_bits[index])),
                            &[rows, columns],
                        )
                        .unwrap();
                        let transposed_at =
                            |index: usize| (index % columns) * rows + index / columns;

                        assert_eq!(
                            product_bits(&left, &packed),
                            (0..n)
                                .map(|index| mul_expected_bits(
                                    left_bits[transposed_at(index)],
                                    right_bits[index]
                                ))
                                .collect::<Vec<_>>(),
                            "{kernel} transposed*packed {rows}x{columns} offset={offset}"
                        );
                        assert_eq!(
                            product_bits(&packed, &left),
                            (0..n)
                                .map(|index| mul_expected_bits(
                                    right_bits[index],
                                    left_bits[transposed_at(index)]
                                ))
                                .collect::<Vec<_>>(),
                            "{kernel} packed*transposed {rows}x{columns} offset={offset}"
                        );
                    }
                }
            }

            // Rank-three general cursor with differing operand permutations.
            let left_bits: Vec<_> = (0..24).map(|i| MUL_SPECIAL[(i * 5) % 14]).collect();
            let right_bits: Vec<_> = (0..24).map(|i| MUL_SPECIAL[(i * 3 + 7) % 14]).collect();

            for offset in [0, 1, 4] {
                let left = offset_encoded_view(&left_bits, (&[2, 3, 4], &[4, 8, 24]), offset);
                let right = offset_encoded_view(&right_bits, (&[2, 3, 4], &[48, 16, 4]), offset);
                let result = product_bits(&left, &right);

                for outer in 0..2 {
                    for middle in 0..3 {
                        for inner in 0..4 {
                            let at = (outer * 3 + middle) * 4 + inner;
                            assert_eq!(
                                result[at],
                                mul_expected_bits(
                                    left_bits[outer + middle * 2 + inner * 6],
                                    right_bits[at]
                                ),
                                "{kernel} rank3 offset={offset} at={at}"
                            );
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn mul_nan_bits_do_not_depend_on_the_cpu_feature_mask() {
    use crate::runtime::{BuiltinCpuProvider, CpuFeatures, Runtime};

    let pairs = mul_special_pairs();
    let detected = CpuFeatures::detect();

    for features in [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(true),
        detected.with_avx512f(false),
        detected,
    ] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for length in [196usize, 197, 199, 211] {
                let window: Vec<_> = (0..length)
                    .map(|index| pairs[index % pairs.len()])
                    .collect();
                let left =
                    Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.0)), &[length])
                        .unwrap();
                let right =
                    Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.1)), &[length])
                        .unwrap();

                assert_eq!(
                    product_bits(&left, &right),
                    window
                        .iter()
                        .map(|&(left, right)| mul_expected_bits(left, right))
                        .collect::<Vec<_>>(),
                    "{features:?} length={length}"
                );
            }
        });
    }
}

#[test]
#[cfg(feature = "parallel")]
fn mul_nan_bits_are_identical_in_pooled_teams_and_odd_tails() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_FOCUSED_MUL_SPECIAL",
        "ops::shared::tests::mul_nan_bits::mul_nan_bits_are_identical_in_pooled_teams_and_odd_tails",
    ) {
        return;
    }

    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, HardwareProfile, Runtime};

    if HardwareProfile::detect().logical_processor_count() < 2 {
        return;
    }

    let pairs = mul_special_pairs();
    for kernel in mul_kernels() {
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
            for n in [65_536 + 17, 65_536 + 31] {
                let window: Vec<_> = (0..n).map(|index| pairs[index % pairs.len()]).collect();
                let left =
                    Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.0)), &[n])
                        .unwrap();
                let right =
                    Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.1)), &[n])
                        .unwrap();

                runtime.clear_selected_paths();
                let result = product_bits(&left, &right);

                assert_eq!(runtime.selected_paths()[0].workers(), 2, "{kernel}");
                assert_eq!(
                    result,
                    window
                        .iter()
                        .map(|&(left, right)| mul_expected_bits(left, right))
                        .collect::<Vec<_>>(),
                    "{kernel} n={n}"
                );
            }
        });
    }
}

#[test]
fn mul_vjp_nan_bits_follow_the_forward_rule_on_every_cpu_feature_mask() {
    use crate::BackwardOptions;
    use crate::runtime::{BuiltinCpuProvider, CpuFeatures, Runtime};

    let pairs = mul_special_pairs();
    let detected = CpuFeatures::detect();

    for features in [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(true),
        detected.with_avx512f(false),
        detected,
    ] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for length in [196usize, 197, 199, 211] {
                let window: Vec<_> = (0..length)
                    .map(|index| pairs[index % pairs.len()])
                    .collect();
                let seeds: Vec<_> = (0..length)
                    .map(|index| pairs[(index * 5 + 3) % pairs.len()].0)
                    .collect();

                let tensor = |bits: &mut dyn Iterator<Item = u32>| {
                    Tensor::from_iter(bits.map(f32::from_bits), &[length]).unwrap()
                };
                let x = tensor(&mut window.iter().map(|pair| pair.0))
                    .requires_grad(true)
                    .unwrap();
                let y = tensor(&mut window.iter().map(|pair| pair.1))
                    .requires_grad(true)
                    .unwrap();
                let seed = tensor(&mut seeds.iter().copied());

                x.mul(&y)
                    .unwrap()
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                let bits = |gradient: Tensor| -> Vec<u32> {
                    gradient
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                };
                assert_eq!(
                    bits(x.grad().unwrap()),
                    (0..length)
                        .map(|index| mul_expected_bits(seeds[index], window[index].1))
                        .collect::<Vec<_>>(),
                    "{features:?} length={length} dx"
                );
                assert_eq!(
                    bits(y.grad().unwrap()),
                    (0..length)
                        .map(|index| mul_expected_bits(seeds[index], window[index].0))
                        .collect::<Vec<_>>(),
                    "{features:?} length={length} dy"
                );
            }
        });
    }
}
