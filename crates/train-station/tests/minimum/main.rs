//! `minimum` selection, tie, IEEE and error contract on the public API; gradients are in `gradient`.
use std::collections::BTreeSet;

mod gradient;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor};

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

const QUIET_NAN_BITS: u32 = 0x7fc0_0000;

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["minimum_cpu_scalar"];
    for (name, available) in [
        ("minimum_cpu_sse", host.sse2()),
        ("minimum_cpu_avx2", host.avx2()),
        ("minimum_cpu_avx512", host.avx512f()),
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

/// Every ordered pair of value classes: `left` varies slowly, `right` quickly.
fn pair_grid() -> (Vec<f32>, Vec<f32>) {
    let left = (0..SPECIAL.len() * SPECIAL.len())
        .map(|flat| f32::from_bits(SPECIAL[flat / SPECIAL.len()]))
        .collect();
    let right = (0..SPECIAL.len() * SPECIAL.len())
        .map(|flat| f32::from_bits(SPECIAL[flat % SPECIAL.len()]))
        .collect();
    (left, right)
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|axis| {
            let dimension = |shape: &[usize]| {
                (axis + shape.len() >= rank).then(|| shape[axis + shape.len() - rank])
            };
            match (dimension(left), dimension(right)) {
                (Some(1) | None, Some(other)) | (Some(other), Some(1) | None) => other,
                (Some(same), Some(_)) => same,
                (None, None) => 1,
            }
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

/// The minimum of one pair written from the definition: either NaN gives the canonical quiet
/// NaN, a smaller right operand wins and a tie (including `+0` against `-0`) keeps the left bits.
fn minimum_bits(left: f32, right: f32) -> u32 {
    if left.is_nan() || right.is_nan() {
        QUIET_NAN_BITS
    } else if right < left {
        right.to_bits()
    } else {
        left.to_bits()
    }
}

type Operand<'a> = (&'a [usize], &'a [f32]);

fn reference(left: Operand, right: Operand) -> (Vec<usize>, Vec<u32>) {
    let out = broadcast_shape(left.0, right.0);
    let numel: usize = out.iter().product();

    let selected = (0..numel)
        .map(|flat| {
            minimum_bits(
                left.1[operand_index(left.0, &out, flat)],
                right.1[operand_index(right.0, &out, flat)],
            )
        })
        .collect();

    (out, selected)
}

fn assert_minimum(operands: [&Tensor; 2], expected: &(Vec<usize>, Vec<u32>)) {
    let [left, right] = operands;
    let output = left.minimum(right).unwrap();

    assert_eq!(output.shape(), expected.0.as_slice());
    assert_eq!(bits(&output), expected.1);
}

#[test]
fn every_ordered_value_class_pair_matches_the_definition() {
    let (left, right) = pair_grid();
    let tie_zero =
        |first: u32, second: u32| minimum_bits(f32::from_bits(first), f32::from_bits(second));
    // The definition itself: ties keep the left bits, NaN is canonical.
    assert_eq!(tie_zero(0, 0x8000_0000), 0);
    assert_eq!(tie_zero(0x8000_0000, 0), 0x8000_0000);
    assert_eq!(tie_zero(0x7f80_0000, 0x7f80_0000), 0x7f80_0000);

    for runtime in runtimes() {
        runtime.enter(|| {
            let expected = reference((&[100], &left), (&[100], &right));
            assert_minimum(
                [&float_tensor(&left, &[100]), &float_tensor(&right, &[100])],
                &expected,
            );

            // The same pairs in the other operand order.
            let swapped = reference((&[100], &right), (&[100], &left));
            assert_minimum(
                [&float_tensor(&right, &[100]), &float_tensor(&left, &[100])],
                &swapped,
            );

            // A [10, 1] column against a [1, 10] row reaches every pair through broadcasting.
            let column: Vec<f32> = SPECIAL.iter().map(|&value| f32::from_bits(value)).collect();
            let expected = reference((&[10, 1], &column), (&[1, 10], &column));
            assert_minimum(
                [
                    &float_tensor(&column, &[10, 1]),
                    &float_tensor(&column, &[1, 10]),
                ],
                &expected,
            );
        });
    }
}

#[test]
fn selection_matches_the_definition_for_every_shape_class() {
    let packed_lengths = [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099];
    let mut cases: Vec<[Vec<usize>; 2]> = packed_lengths
        .iter()
        .map(|&length| [vec![length], vec![length]])
        .collect();
    let shaped: [[&[usize]; 2]; 12] = [
        // Rank zero against rank zero and against vectors, and empty outputs.
        [&[], &[]],
        [&[4], &[]],
        [&[], &[5]],
        [&[0, 2], &[1, 2]],
        [&[0], &[]],
        [&[3, 0], &[1]],
        [&[1], &[0]],
        [&[2, 0], &[2, 1]],
        // Size-one axes against a higher rank, and a prefix rank.
        [&[4, 1, 3], &[3]],
        [&[4, 1, 3], &[2, 1]],
        // A heap-rank shape (rank 9 > 8) with broadcasting on both sides.
        [&[2, 1, 2, 1, 2, 1, 2, 1, 2], &[1, 2, 1, 2, 1, 2, 1, 2, 1]],
        [&[3, 1], &[1, 4]],
    ];
    cases.extend(shaped.map(|shapes| shapes.map(<[usize]>::to_vec)));

    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for [left_shape, right_shape] in &cases {
                let count = |shape: &[usize]| shape.iter().product::<usize>();
                let left_values = pattern(count(left_shape), 0);
                let right_values = pattern(count(right_shape), 4);

                let expected = reference((left_shape, &left_values), (right_shape, &right_values));
                assert_minimum(
                    [
                        &float_tensor(&left_values, left_shape),
                        &float_tensor(&right_values, right_shape),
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
fn strided_offset_and_expanded_operands_select_in_logical_order() {
    let left_base = pattern(6, 0);
    let right_base = pattern(9, 5);
    // left: a [3, 2] base transposed to [2, 3] then viewed [2, 1, 3].
    let left_logical: Vec<f32> = (0..6)
        .map(|flat| left_base[(flat % 3) * 2 + flat / 3])
        .collect();
    // right: row 2 of a [3, 3] base, a byte-offset [1, 3] view.
    let right_logical = right_base[6..9].to_vec();

    for runtime in runtimes() {
        runtime.enter(|| {
            let left = float_tensor(&left_base, &[3, 2])
                .transpose(0, 1)
                .unwrap()
                .unsqueeze(1)
                .unwrap();
            let right = float_tensor(&right_base, &[3, 3])
                .slice(0, SliceRange::new(2, 3))
                .unwrap();

            let expected = reference((&[2, 1, 3], &left_logical), (&[1, 3], &right_logical));
            assert_minimum([&left, &right], &expected);

            // The operands swap sides.
            let expected = reference((&[1, 3], &right_logical), (&[2, 1, 3], &left_logical));
            assert_minimum([&right, &left], &expected);

            // A stride-zero expanded operand against a transposed one.
            let wide = float_tensor(&right_base[..2], &[2])
                .unsqueeze(0)
                .unwrap()
                .expand(&[3, 2])
                .unwrap();
            let wide_logical: Vec<f32> = (0..6).map(|flat| right_base[flat % 2]).collect();
            let columns = float_tensor(&left_base, &[2, 3]).transpose(0, 1).unwrap();
            let columns_logical: Vec<f32> = (0..6)
                .map(|flat| left_base[(flat % 2) * 3 + flat / 2])
                .collect();

            let expected = reference((&[3, 2], &columns_logical), (&[3, 2], &wide_logical));
            assert_minimum([&columns, &wide], &expected);
        });
    }
}

#[test]
fn misuse_is_refused_by_kind() {
    let values = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let kind =
        |result: Result<Tensor, train_station::TensorError>| result.map(|_| ()).unwrap_err().kind();

    let integers = Tensor::from_slice(&[1i64, 2]).unwrap();

    assert_eq!(
        integers.minimum(&values).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0]
    );
    assert_eq!(
        values.minimum(&integers).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0]
    );
    let doubles = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    assert_eq!(
        values.minimum(&doubles).unwrap().to_vec::<f64>().unwrap(),
        [1.0, 2.0]
    );

    for dtype in [&train_station::C64_DTYPE, &train_station::C128_DTYPE] {
        let complex = values.cast(dtype).unwrap();
        assert_eq!(kind(complex.minimum(&values)), ErrorKind::Dtype);
        assert_eq!(kind(values.minimum(&complex)), ErrorKind::Dtype);
    }
    let wrong_length = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    assert_eq!(kind(values.minimum(&wrong_length)), ErrorKind::Shape);
    assert_eq!(kind(wrong_length.minimum(&values)), ErrorKind::Shape);
    let zero_against_two = Tensor::zeros(&[0]).unwrap();
    assert_eq!(kind(zero_against_two.minimum(&values)), ErrorKind::Shape);
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7]).unwrap();
            let other = Tensor::from_slice(&[3.0f32, 0.5]).unwrap();

            // The failing lane would lose to `other` anyway (0.5 is the smaller value); the whole call
            // still fails.
            let outcome = source
                .gather(0, &bad_index)
                .unwrap()
                .minimum(&other)
                .and_then(|selected| selected.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            let outcome = other
                .minimum(&source.gather(0, &bad_index).unwrap())
                .and_then(|selected| selected.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            // The inputs are intact and a valid producer succeeds afterwards.
            let good_index = Tensor::from_slice(&[1i64, 0]).unwrap();
            let selected = source
                .gather(0, &good_index)
                .unwrap()
                .minimum(&other)
                .unwrap();

            assert_eq!(selected.to_vec::<f32>().unwrap(), vec![2.0, 0.5]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0]);
        });
    }
}
