//! `ge` NaN, signed-zero, shape, dtype, error and detached-Bool contract on the public API for the
//! F32, I64 and Bool operands; the F64, half and mixed-pair rows stay with their own owners.
//! Refusals, the detached result and producer failure are in `state`; shape classes and strided
//! operands are in `layout`.

mod layout;
mod state;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{Bool, BuiltinCpuProvider, Runtime, Tensor};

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
            ("ge_cpu_scalar", true),
            ("ge_cpu_sse", host.sse2()),
            ("ge_cpu_avx2", host.avx2()),
            ("ge_cpu_avx512", host.avx512f()),
        ],
        Lane::Integer => &[
            ("ge_int_cpu_portable", true),
            ("ge_int_cpu_avx2", host.avx2()),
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

/// The greater-or-equal of every broadcast pair written from the definition: Rust's `>=` on `f32`
/// and `i64` is IEEE (any NaN operand gives false, `-0 >= +0` and `+0 >= -0` are true, `x >= x` is
/// true for every non-NaN `x`, `+inf >= x` is true for every non-NaN `x`) and exact on integers.
fn reference<T: PartialOrd + Copy>(left: Operand<T>, right: Operand<T>) -> (Vec<usize>, Vec<Bool>) {
    let out = broadcast_shape(left.0, right.0);
    let numel: usize = out.iter().product();

    let relation = (0..numel)
        .map(|flat| {
            let first = left.1[operand_index(left.0, &out, flat)];
            let second = right.1[operand_index(right.0, &out, flat)];
            Bool::from_bool(first >= second)
        })
        .collect();

    (out, relation)
}

fn assert_ge_result(operands: [&Tensor; 2], expected: &(Vec<usize>, Vec<Bool>)) {
    let [left, right] = operands;
    let output = left.ge(right).unwrap();

    assert_eq!(output.shape(), expected.0.as_slice());
    assert_eq!(
        output.dtype().identity(),
        train_station::BOOL_DTYPE.identity()
    );
    assert_eq!(output.to_vec::<Bool>().unwrap(), expected.1);
}

#[test]
fn every_ordered_float_value_class_pair_matches_ieee_greater_or_equal() {
    let classes: Vec<f32> = SPECIAL.iter().map(|&value| f32::from_bits(value)).collect();
    let (left, right) = pair_grid(&classes);

    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let expected = reference((&[100], &left), (&[100], &right));
            assert_ge_result(
                [&float_tensor(&left, &[100]), &float_tensor(&right, &[100])],
                &expected,
            );

            // The same pairs in the other operand order.
            let swapped = reference((&[100], &right), (&[100], &left));
            assert_ge_result(
                [&float_tensor(&right, &[100]), &float_tensor(&left, &[100])],
                &swapped,
            );

            // A [10, 1] column against a [1, 10] row reaches every pair through broadcasting.
            let expected = reference((&[10, 1], &classes), (&[1, 10], &classes));
            assert_ge_result(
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

            // Signed zeros tie and tying satisfies `>=`, a NaN operand gives false, equal
            // infinities tie and 1 is at or above -1.
            let forward = negative_zero.ge(&positive_zero).unwrap();
            assert_eq!(forward.to_vec::<Bool>().unwrap(), [1, 1, 0, 1, 1].map(Bool));

            // The order is reflexive everywhere except NaN.
            let reflexive = negative_zero.ge(&negative_zero).unwrap();
            assert_eq!(
                reflexive.to_vec::<Bool>().unwrap(),
                [1, 1, 0, 1, 1].map(Bool)
            );

            // Infinities order against finite values and against each other, and the relation
            // is antisymmetric: for distinct non-NaN a, b exactly one of `a >= b` and `b >= a`
            // holds.
            let low = Tensor::from_slice(&[f32::NEG_INFINITY, -1.0, 0.0, 1.0, f32::MAX]).unwrap();
            let high = Tensor::from_slice(&[-1.0f32, 0.0, 1.0, f32::MAX, f32::INFINITY]).unwrap();

            assert_eq!(
                low.ge(&high).unwrap().to_vec::<Bool>().unwrap(),
                [0, 0, 0, 0, 0].map(Bool)
            );
            assert_eq!(
                high.ge(&low).unwrap().to_vec::<Bool>().unwrap(),
                [1, 1, 1, 1, 1].map(Bool)
            );

            // A NaN of either sign and payload is neither at nor above any value, itself and
            // another NaN included.
            let quiet = Tensor::from_iter([f32::from_bits(0x7fc1_2345)], &[1]).unwrap();
            let negative = Tensor::from_iter([f32::from_bits(0xff81_2345)], &[1]).unwrap();
            let one = Tensor::from_slice(&[1.0f32]).unwrap();

            for (first, second) in [
                (&quiet, &quiet),
                (&quiet, &negative),
                (&negative, &quiet),
                (&quiet, &one),
                (&one, &quiet),
                (&negative, &one),
                (&one, &negative),
            ] {
                assert_eq!(
                    first.ge(second).unwrap().to_vec::<Bool>().unwrap(),
                    [Bool(0)]
                );
            }
        });
    }
}

#[test]
fn every_ordered_integer_value_pair_is_exact() {
    let (left, right) = pair_grid(&INTEGERS);

    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let expected = reference((&[100], &left), (&[100], &right));
            assert_ge_result(
                [
                    &integer_tensor(&left, &[100]),
                    &integer_tensor(&right, &[100]),
                ],
                &expected,
            );

            let swapped = reference((&[100], &right), (&[100], &left));
            assert_ge_result(
                [
                    &integer_tensor(&right, &[100]),
                    &integer_tensor(&left, &[100]),
                ],
                &swapped,
            );

            let expected = reference((&[10, 1], &INTEGERS), (&[1, 10], &INTEGERS));
            assert_ge_result(
                [
                    &integer_tensor(&INTEGERS, &[10, 1]),
                    &integer_tensor(&INTEGERS, &[1, 10]),
                ],
                &expected,
            );
        });
    }

    // 2^53 and 2^53 + 1 are one f64 value but two integers: the comparison never goes through a
    // float, so the order holds in one direction only, and the extremes bracket every value.
    let first = Tensor::from_slice(&[(1i64 << 53)]).unwrap();
    let second = Tensor::from_slice(&[(1i64 << 53) + 1]).unwrap();

    assert_eq!(
        first.ge(&second).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0)]
    );
    assert_eq!(
        second.ge(&first).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );

    let minimum = Tensor::from_slice(&[i64::MIN]).unwrap();
    let maximum = Tensor::from_slice(&[i64::MAX]).unwrap();

    assert_eq!(
        minimum.ge(&maximum).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0)]
    );
    assert_eq!(
        maximum.ge(&minimum).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );
    assert_eq!(
        maximum.ge(&maximum).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );
}

#[test]
fn bool_operands_order_true_at_or_above_false() {
    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let left = Tensor::from_slice(&[Bool(0), Bool(0), Bool(1), Bool(1)]).unwrap();
            let right = Tensor::from_slice(&[Bool(0), Bool(1), Bool(0), Bool(1)]).unwrap();

            let output = left.ge(&right).unwrap();
            assert_eq!(output.to_vec::<Bool>().unwrap(), [1, 0, 1, 1].map(Bool));
            let swapped = right.ge(&left).unwrap();
            assert_eq!(swapped.to_vec::<Bool>().unwrap(), [1, 1, 0, 1].map(Bool));

            let scalar = Tensor::scalar(Bool(1)).unwrap();
            assert_eq!(
                left.ge(&scalar).unwrap().to_vec::<Bool>().unwrap(),
                [0, 0, 1, 1].map(Bool)
            );
            assert_eq!(
                scalar.ge(&left).unwrap().to_vec::<Bool>().unwrap(),
                [1, 1, 1, 1].map(Bool)
            );
        });
    }
}
