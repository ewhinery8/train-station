//! `ne` NaN, signed-zero, shape, dtype, error and detached-Bool contract on the public API for the
//! F32, I64 and Bool operands; the F64, half and mixed-pair rows stay with their own owners.
//! Refusals, the detached result and producer failure are in `state`.
use std::collections::BTreeSet;

mod state;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{Bool, BuiltinCpuProvider, Runtime, SliceRange, Tensor};

/// NaN payloads of both signs (one signaling), both infinities, both zeros, a subnormal and
/// finite values.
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

/// Integer values at the extremes and at the first float-inexact neighbors of 2^53.
const INTEGERS: [i64; 10] = [
    i64::MIN,
    i64::MIN + 1,
    -1,
    0,
    1,
    2,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 1,
    i64::MAX,
];

/// The operand family whose kernels a forced runtime selects: forcing a float kernel for an
/// integer operand (or the reverse) is an ineligible request.
#[derive(Clone, Copy, Debug)]
enum Lane {
    Float,
    Integer,
}

/// Kernel names that exist on this host for one lane, scalar first.
fn forced_kernels(host: CpuFeatures, lane: Lane) -> Vec<&'static str> {
    let candidates: &[(&str, bool)] = match lane {
        Lane::Float => &[
            ("ne_cpu_scalar", true),
            ("ne_cpu_sse", host.sse2()),
            ("ne_cpu_avx2", host.avx2()),
            ("ne_cpu_avx512", host.avx512f()),
        ],
        Lane::Integer => &[
            ("ne_int_cpu_portable", true),
            ("ne_int_cpu_avx2", host.avx2()),
        ],
    };

    candidates
        .iter()
        .filter_map(|&(name, available)| available.then_some(name))
        .collect()
}

/// One runtime per forced kernel of the lane and worker count, plus the automatic choice.
fn runtimes(lane: Lane) -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![DispatchMode::automatic()];
    dispatches.extend(
        forced_kernels(host, lane)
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

fn integer_pattern(count: usize, offset: usize) -> Vec<i64> {
    (0..count)
        .map(|index| INTEGERS[(index * 3 + offset) % INTEGERS.len()])
        .collect()
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn integer_tensor(values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

/// A forced-order grid: `left` varies slowly and `right` quickly over every ordered pair.
fn pair_grid<T: Copy>(classes: &[T]) -> (Vec<T>, Vec<T>) {
    let count = classes.len();
    let left = (0..count * count)
        .map(|flat| classes[flat / count])
        .collect();
    let right = (0..count * count)
        .map(|flat| classes[flat % count])
        .collect();
    (left, right)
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

type Operand<'a, T> = (&'a [usize], &'a [T]);

/// The inequality of every broadcast pair written from the definition: Rust's `!=` on `f32` and
/// `i64` is IEEE (NaN unequal to everything including itself, `-0 != +0` is false) and exact.
fn reference<T: PartialEq + Copy>(left: Operand<T>, right: Operand<T>) -> (Vec<usize>, Vec<Bool>) {
    let out = broadcast_shape(left.0, right.0);
    let numel: usize = out.iter().product();
    let unequal = (0..numel)
        .map(|flat| {
            let first = left.1[operand_index(left.0, &out, flat)];
            let second = right.1[operand_index(right.0, &out, flat)];
            Bool::from_bool(first != second)
        })
        .collect();
    (out, unequal)
}

fn assert_ne_result(operands: [&Tensor; 2], expected: &(Vec<usize>, Vec<Bool>)) {
    let [left, right] = operands;
    let output = left.ne(right).unwrap();
    assert_eq!(output.shape(), expected.0.as_slice());
    assert_eq!(
        output.dtype().identity(),
        train_station::BOOL_DTYPE.identity()
    );
    assert_eq!(output.to_vec::<Bool>().unwrap(), expected.1);
}

#[test]
fn every_ordered_float_value_class_pair_matches_ieee_inequality() {
    let classes: Vec<f32> = SPECIAL.iter().map(|&value| f32::from_bits(value)).collect();
    let (left, right) = pair_grid(&classes);

    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let expected = reference((&[100], &left), (&[100], &right));
            assert_ne_result(
                [&float_tensor(&left, &[100]), &float_tensor(&right, &[100])],
                &expected,
            );
            // The same pairs in the other operand order.
            let swapped = reference((&[100], &right), (&[100], &left));
            assert_ne_result(
                [&float_tensor(&right, &[100]), &float_tensor(&left, &[100])],
                &swapped,
            );
            // A [10, 1] column against a [1, 10] row reaches every pair through broadcasting.
            let expected = reference((&[10, 1], &classes), (&[1, 10], &classes));
            assert_ne_result(
                [
                    &float_tensor(&classes, &[10, 1]),
                    &float_tensor(&classes, &[1, 10]),
                ],
                &expected,
            );
        });
    }
}

#[test]
fn ieee_relations_hold_for_the_named_value_classes() {
    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let negative_zero =
                Tensor::from_slice(&[-0.0f32, 0.0, f32::NAN, f32::INFINITY, 1.0]).unwrap();
            let positive_zero =
                Tensor::from_slice(&[0.0f32, -0.0, f32::NAN, f32::INFINITY, -1.0]).unwrap();
            // Signed zeros are not unequal, NaN is unequal to itself and to everything, equal
            // infinities are not unequal.
            let forward = negative_zero.ne(&positive_zero).unwrap();
            assert_eq!(forward.to_vec::<Bool>().unwrap(), [0, 0, 1, 0, 1].map(Bool));

            // Inequality is symmetric and reflexively true only at NaN.
            let backward = positive_zero.ne(&negative_zero).unwrap();
            assert_eq!(
                forward.to_vec::<Bool>().unwrap(),
                backward.to_vec::<Bool>().unwrap()
            );
            let reflexive = negative_zero.ne(&negative_zero).unwrap();
            assert_eq!(
                reflexive.to_vec::<Bool>().unwrap(),
                [0, 0, 1, 0, 0].map(Bool)
            );

            // Two NaN payloads of opposite sign are unequal, and a NaN is unequal to itself.
            let quiet = Tensor::from_iter([f32::from_bits(0x7fc1_2345)], &[1]).unwrap();
            let negative = Tensor::from_iter([f32::from_bits(0xff81_2345)], &[1]).unwrap();
            assert_eq!(
                quiet.ne(&negative).unwrap().to_vec::<Bool>().unwrap(),
                [Bool(1)]
            );
            assert_eq!(
                quiet.ne(&quiet).unwrap().to_vec::<Bool>().unwrap(),
                [Bool(1)]
            );
        });
    }
}

#[test]
fn every_ordered_integer_value_pair_is_exact() {
    let (left, right) = pair_grid(&INTEGERS);

    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let expected = reference((&[100], &left), (&[100], &right));
            assert_ne_result(
                [
                    &integer_tensor(&left, &[100]),
                    &integer_tensor(&right, &[100]),
                ],
                &expected,
            );
            let swapped = reference((&[100], &right), (&[100], &left));
            assert_ne_result(
                [
                    &integer_tensor(&right, &[100]),
                    &integer_tensor(&left, &[100]),
                ],
                &swapped,
            );
            let expected = reference((&[10, 1], &INTEGERS), (&[1, 10], &INTEGERS));
            assert_ne_result(
                [
                    &integer_tensor(&INTEGERS, &[10, 1]),
                    &integer_tensor(&INTEGERS, &[1, 10]),
                ],
                &expected,
            );
        });
    }

    // 2^53 and 2^53 + 1 are one f64 value but two integers: the comparison never goes through a float.
    let first = Tensor::from_slice(&[(1i64 << 53)]).unwrap();
    let second = Tensor::from_slice(&[(1i64 << 53) + 1]).unwrap();
    assert_eq!(
        first.ne(&second).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );
}

#[test]
fn bool_operands_compare_as_exact_bytes() {
    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let left = Tensor::from_slice(&[Bool(0), Bool(0), Bool(1), Bool(1)]).unwrap();
            let right = Tensor::from_slice(&[Bool(0), Bool(1), Bool(0), Bool(1)]).unwrap();
            let output = left.ne(&right).unwrap();
            assert_eq!(output.to_vec::<Bool>().unwrap(), [0, 1, 1, 0].map(Bool));
            let scalar = Tensor::scalar(Bool(1)).unwrap();
            assert_eq!(
                left.ne(&scalar).unwrap().to_vec::<Bool>().unwrap(),
                [1, 1, 0, 0].map(Bool)
            );
        });
    }
}

/// Every shape class of one operand dtype.
fn shape_cases() -> Vec<[Vec<usize>; 2]> {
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
    cases
}

#[test]
fn inequality_matches_the_definition_for_every_shape_class() {
    let cases = shape_cases();
    let count = |shape: &[usize]| shape.iter().product::<usize>();

    for lane in [Lane::Float, Lane::Integer] {
        let mut reached = BTreeSet::new();
        for runtime in runtimes(lane) {
            runtime.clear_selected_paths();
            runtime.enter(|| {
                for [left_shape, right_shape] in &cases {
                    match lane {
                        Lane::Float => {
                            let left_values = pattern(count(left_shape), 0);
                            let right_values = pattern(count(right_shape), 4);
                            let expected =
                                reference((left_shape, &left_values), (right_shape, &right_values));
                            assert_ne_result(
                                [
                                    &float_tensor(&left_values, left_shape),
                                    &float_tensor(&right_values, right_shape),
                                ],
                                &expected,
                            );
                        }
                        Lane::Integer => {
                            let left_values = integer_pattern(count(left_shape), 0);
                            let right_values = integer_pattern(count(right_shape), 4);
                            let expected =
                                reference((left_shape, &left_values), (right_shape, &right_values));
                            assert_ne_result(
                                [
                                    &integer_tensor(&left_values, left_shape),
                                    &integer_tensor(&right_values, right_shape),
                                ],
                                &expected,
                            );
                        }
                    }
                }
            });
            reached.extend(runtime.selected_paths().iter().map(|path| path.name));
        }

        // Every host-available kernel actually ran, not only the automatic choice.
        for name in forced_kernels(CpuFeatures::detect(), lane) {
            assert!(reached.contains(name), "{name} was not selected");
        }
    }
}

#[test]
fn strided_offset_and_expanded_operands_compare_in_logical_order() {
    let left_base = pattern(6, 0);
    let right_base = pattern(9, 5);
    // left: a [3, 2] base transposed to [2, 3] then viewed [2, 1, 3].
    let left_logical: Vec<f32> = (0..6)
        .map(|flat| left_base[(flat % 3) * 2 + flat / 3])
        .collect();
    // right: row 2 of a [3, 3] base, a byte-offset [1, 3] view.
    let right_logical = right_base[6..9].to_vec();

    for runtime in runtimes(Lane::Float) {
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
            assert_ne_result([&left, &right], &expected);
            // The operands swap sides.
            let expected = reference((&[1, 3], &right_logical), (&[2, 1, 3], &left_logical));
            assert_ne_result([&right, &left], &expected);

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
            assert_ne_result([&columns, &wide], &expected);
        });
    }
}

#[test]
fn strided_and_offset_integer_operands_compare_in_logical_order() {
    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let integer_base = integer_pattern(6, 0);
            let integer_logical: Vec<i64> = (0..6)
                .map(|flat| integer_base[(flat % 2) * 3 + flat / 2])
                .collect();
            let transposed = integer_tensor(&integer_base, &[2, 3])
                .transpose(0, 1)
                .unwrap();
            let sliced = integer_tensor(&integer_base, &[3, 2])
                .slice(0, SliceRange::new(1, 2))
                .unwrap();
            let sliced_logical = integer_base[2..4].to_vec();
            let expected = reference((&[3, 2], &integer_logical), (&[1, 2], &sliced_logical));
            assert_ne_result([&transposed, &sliced], &expected);
        });
    }
}
