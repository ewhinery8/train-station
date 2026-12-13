//! `where_cond` selection, IEEE and error contract on the public API; gradients are in `gradient`.
use std::collections::BTreeSet;

mod broadcast;
mod gradient;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{Bool, BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor};

/// NaN payloads of both signs, both infinities, both zeros, a subnormal and finite values.
const SPECIAL: [u32; 10] = [
    0x7fc12345,
    0xff812345,
    0x7f800000,
    0xff800000,
    0,
    0x8000_0000,
    1,
    0x3f80_0000,
    0xc049_0fdb,
    0x7f7f_ffff,
];

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["where_cond_cpu_scalar"];

    for (name, available) in [
        ("where_cond_cpu_sse", host.sse2()),
        ("where_cond_cpu_avx2", host.avx2()),
        ("where_cond_cpu_avx512", host.avx512f()),
    ] {
        if available {
            kernels.push(name);
        }
    }

    kernels
}

/// One runtime per forced kernel and worker count, plus the automatic choice.
fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![DispatchMode::automatic()];
    dispatches.extend(
        forced_kernels(host)
            .into_iter()
            .map(|name| DispatchMode::force(name, "1.0.0")),
    );

    let mut runtimes = Vec::new();
    for dispatch in dispatches {
        for workers in [1, 4] {
            runtimes.push(
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(host)
                    .dispatch_mode(dispatch.clone())
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(64)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
            );
        }
    }

    runtimes
}

fn pattern(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|index| f32::from_bits(SPECIAL[(index * 3 + offset) % SPECIAL.len()]))
        .collect()
}

fn flags(count: usize, salt: usize) -> Vec<u8> {
    (0..count)
        .map(|index| u8::from(!(index * 5 + salt).is_multiple_of(3)))
        .collect()
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bool_tensor(values: &[u8], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(Bool), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn broadcast_shape(shapes: &[&[usize]]) -> Vec<usize> {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap();
    (0..rank)
        .map(|axis| {
            shapes
                .iter()
                .filter(|shape| axis + shape.len() >= rank)
                .map(|shape| shape[axis + shape.len() - rank])
                .fold(
                    1,
                    |kept, dimension| if dimension == 1 { kept } else { dimension },
                )
        })
        .collect()
}

/// Row-major offset into an operand of `shape` for flat index `flat` of the output `out`.
fn operand_index(shape: &[usize], out: &[usize], flat: usize) -> usize {
    let skipped = out.len() - shape.len();
    let mut rest = flat;
    let mut stride = 1;
    let mut index = 0;

    for axis in (0..out.len()).rev() {
        let coordinate = rest % out[axis];
        rest /= out[axis];
        if axis >= skipped {
            let own = shape[axis - skipped];
            if own != 1 {
                index += coordinate * stride;
            }
            stride *= own;
        }
    }

    index
}

type Operand<'a, T> = (&'a [usize], &'a [T]);

/// Selection written from the definition, not from the library's strides.
fn reference(
    taken: Operand<f32>,
    condition: Operand<u8>,
    other: Operand<f32>,
) -> (Vec<usize>, Vec<u32>) {
    let out = broadcast_shape(&[taken.0, condition.0, other.0]);
    let numel: usize = out.iter().product();

    let selected = (0..numel)
        .map(|flat| {
            if condition.1[operand_index(condition.0, &out, flat)] != 0 {
                taken.1[operand_index(taken.0, &out, flat)].to_bits()
            } else {
                other.1[operand_index(other.0, &out, flat)].to_bits()
            }
        })
        .collect();

    (out, selected)
}

fn assert_selection(operands: [&Tensor; 3], expected: &(Vec<usize>, Vec<u32>)) {
    let [taken, condition, other] = operands;
    let output = taken.where_cond(condition, other).unwrap();
    assert_eq!(output.shape(), expected.0.as_slice());
    assert_eq!(bits(&output), expected.1);
}

#[test]
fn selection_matches_the_definition_for_every_shape_class() {
    let packed_lengths = [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099];
    let mut cases: Vec<[Vec<usize>; 3]> = packed_lengths
        .iter()
        .map(|&length| [vec![length], vec![length], vec![length]])
        .collect();

    let shaped: [[&[usize]; 3]; 10] = [
        // Rank zero, a rank-zero operand beside vectors, and empty outputs.
        [&[], &[], &[]],
        [&[4], &[], &[4]],
        [&[], &[5], &[]],
        [&[0, 2], &[1, 1], &[1, 2]],
        [&[0], &[], &[1]],
        [&[3, 0], &[1], &[1]],
        [&[1], &[0], &[1]],
        // Three-way broadcast, a rank-zero value operand and a heap-rank shape (rank 9 > 8).
        [&[3, 1, 1], &[1, 4, 1], &[1, 1, 5]],
        [&[2, 1], &[1, 3], &[]],
        [
            &[1, 2, 1, 2, 1, 2, 1, 2, 1],
            &[2, 1, 1, 2, 1, 1, 2, 1, 2],
            &[2, 2, 1, 1, 2, 1, 1, 1, 1],
        ],
    ];
    cases.extend(shaped.map(|shapes| shapes.map(<[usize]>::to_vec)));

    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();

        runtime.enter(|| {
            for [taken_shape, condition_shape, other_shape] in &cases {
                let count = |shape: &[usize]| shape.iter().product::<usize>();
                let taken_values = pattern(count(taken_shape), 0);
                let condition_values = flags(count(condition_shape), 1);
                let other_values = pattern(count(other_shape), 4);

                let expected = reference(
                    (taken_shape, &taken_values),
                    (condition_shape, &condition_values),
                    (other_shape, &other_values),
                );

                assert_selection(
                    [
                        &float_tensor(&taken_values, taken_shape),
                        &bool_tensor(&condition_values, condition_shape),
                        &float_tensor(&other_values, other_shape),
                    ],
                    &expected,
                );
            }
        });

        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    // Every host-available kernel actually ran, not only the automatic choice.
    for name in forced_kernels(CpuFeatures::detect()) {
        assert!(reached.contains(name), "{name} was not selected");
    }
}

#[test]
fn selected_bits_survive_nonfinite_alternatives_across_vector_and_tail() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Each supported vector width has full tiles followed by three tail words.
            // Both sides of the boundary contain distinct NaNs and opposite signed zeros.
            for width in [4, 8, 16] {
                let count = width * 2 + 3;
                let taken_words: Vec<u32> = (0..count)
                    .map(|index| match index % 4 {
                        0 => 0x7fc1_0000 + index as u32,
                        1 => 0xff81_0000 + index as u32,
                        2 => 0,
                        _ => 0x8000_0000,
                    })
                    .collect();
                let other_words: Vec<u32> = (0..count)
                    .map(|index| match index % 4 {
                        0 => 0xffc2_0000 + index as u32,
                        1 => 0x7f82_0000 + index as u32,
                        2 => 0x8000_0000,
                        _ => 0,
                    })
                    .collect();

                let taken_values: Vec<_> =
                    taken_words.iter().copied().map(f32::from_bits).collect();
                let other_values: Vec<_> =
                    other_words.iter().copied().map(f32::from_bits).collect();

                let taken = float_tensor(&taken_values, &[count]);
                let other = float_tensor(&other_values, &[count]);

                for condition in [
                    vec![1; count],
                    vec![0; count],
                    flags(count, 0),
                    flags(count, 1),
                ] {
                    let expected: Vec<_> = condition
                        .iter()
                        .enumerate()
                        .map(|(index, flag)| {
                            if *flag != 0 {
                                taken_words[index]
                            } else {
                                other_words[index]
                            }
                        })
                        .collect();

                    assert_eq!(
                        bits(
                            &taken
                                .where_cond(&bool_tensor(&condition, &[count]), &other)
                                .unwrap()
                        ),
                        expected
                    );
                }
            }
        });
    }
}

#[test]
fn strided_operands_select_in_logical_order() {
    let taken_base = pattern(6, 0);
    let other_base = pattern(9, 5);
    let condition_base = flags(4, 2);

    // taken: a [3, 2] base transposed to [2, 3] then viewed [2, 1, 3].
    let taken_logical: Vec<f32> = (0..6)
        .map(|flat| taken_base[(flat % 3) * 2 + flat / 3])
        .collect();

    // other: rows 2..3 of a [3, 3] base, a byte-offset [1, 3] view.
    let other_logical = other_base[6..9].to_vec();

    for runtime in runtimes() {
        runtime.enter(|| {
            let taken = float_tensor(&taken_base, &[3, 2])
                .transpose(0, 1)
                .unwrap()
                .unsqueeze(1)
                .unwrap();
            let condition = bool_tensor(&condition_base, &[4])
                .unsqueeze(0)
                .unwrap()
                .unsqueeze(2)
                .unwrap();
            let other = float_tensor(&other_base, &[3, 3])
                .slice(0, SliceRange::new(2, 3))
                .unwrap();
            let expected = reference(
                (&[2, 1, 3], &taken_logical),
                (&[1, 4, 1], &condition_base),
                (&[1, 3], &other_logical),
            );
            assert_selection([&taken, &condition, &other], &expected);

            // Stride-zero expanded value operand and a transposed condition.
            let wide = float_tensor(&other_base[..2], &[2])
                .unsqueeze(0)
                .unwrap()
                .expand(&[3, 2])
                .unwrap();
            let wide_logical: Vec<f32> = (0..6).map(|flat| other_base[flat % 2]).collect();
            let condition_columns = flags(6, 0);
            let transposed_condition = bool_tensor(&condition_columns, &[2, 3])
                .transpose(0, 1)
                .unwrap();
            let transposed_logical: Vec<u8> = (0..6)
                .map(|flat| condition_columns[(flat % 2) * 3 + flat / 2])
                .collect();
            let columns = float_tensor(&taken_base, &[3, 2]);
            let expected = reference(
                (&[3, 2], &taken_base),
                (&[3, 2], &transposed_logical),
                (&[3, 2], &wide_logical),
            );
            assert_selection([&columns, &transposed_condition, &wide], &expected);
        });
    }
}

#[test]
fn misuse_is_refused_by_kind() {
    let values = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let condition = bool_tensor(&[1, 0], &[2]);
    let kind =
        |result: Result<Tensor, train_station::TensorError>| result.map(|_| ()).unwrap_err().kind();

    assert_eq!(kind(values.where_cond(&values, &values)), ErrorKind::Dtype);
    let wrong_length = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    assert_eq!(
        kind(values.where_cond(&condition, &wrong_length)),
        ErrorKind::Shape
    );
    let wrong_condition = bool_tensor(&[1, 0, 1], &[3]);
    assert_eq!(
        kind(values.where_cond(&wrong_condition, &values)),
        ErrorKind::Shape
    );
}

#[test]
fn mixed_integer_and_float_branches_promote_to_float() {
    let values = Tensor::from_slice(&[1.5f32, 2.5]).unwrap();
    let integers = Tensor::from_slice(&[3i64, 4]).unwrap();
    let condition = bool_tensor(&[1, 0], &[2]);

    assert_eq!(
        integers
            .where_cond(&condition, &values)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [3.0, 2.5]
    );
    assert_eq!(
        values
            .where_cond(&condition, &integers)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.5, 4.0]
    );
}

#[test]
fn an_invalid_producer_fails_even_when_its_lane_is_not_selected() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7]).unwrap();
            let other = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
            let never_taken = bool_tensor(&[0, 0], &[2]);

            let taken = source.gather(0, &bad_index).unwrap();
            let outcome = taken
                .where_cond(&never_taken, &other)
                .and_then(|selected| selected.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            // The inputs are intact and a valid producer succeeds afterwards.
            let good_index = Tensor::from_slice(&[1i64, 0]).unwrap();
            let selected = source
                .gather(0, &good_index)
                .unwrap()
                .where_cond(&bool_tensor(&[1, 0], &[2]), &other)
                .unwrap();
            assert_eq!(selected.to_vec::<f32>().unwrap(), vec![2.0, 4.0]);
        });
    }
}
