//! `bmm` F32 forward contract on the public API: IEEE value classes, shape classes (empty
//! batch, rows, columns and contraction), operand layouts, refusals and late state; gradients
//! are in `gradient`.
//!
//! The expected values are written from the definition the kernels document: an ascending-K
//! fused multiply-add chain from `+0` per output element, or the fused sum tree when the
//! product has one output column, with no batch broadcast.
use train_station::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, DispatchMode, ErrorKind, Runtime,
    SliceRange, Tensor, TensorError,
};

#[path = "../contraction_support/mod.rs"]
mod contraction_support;
mod gradient;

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
    let mut kernels = vec!["bmm_cpu_scalar"];

    for (name, available) in [
        ("bmm_cpu_sse", host.sse2()),
        ("bmm_cpu_avx2", host.avx2() && host.fma()),
        ("bmm_cpu_avx512", host.avx512f() && host.fma()),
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

fn special(index: usize) -> f32 {
    f32::from_bits(SPECIAL[index % SPECIAL.len()])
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

/// Deterministic finite values with full mantissas, so rounding differences show.
fn finite(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 23) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// Extents of one product: `[batch, rows, inner] @ [batch, inner, columns]`.
#[derive(Clone, Copy)]
struct Dims {
    batch: usize,
    rows: usize,
    inner: usize,
    columns: usize,
}

const fn dims([batch, rows, inner, columns]: [usize; 4]) -> Dims {
    Dims {
        batch,
        rows,
        inner,
        columns,
    }
}

/// Logical row-major `[batch, m, k]` and `[batch, k, n]` operands and the bits the definition
/// gives for the `[batch, m, n]` product.
fn expected(shape: Dims, left: &[f32], right: &[f32]) -> Vec<u32> {
    let Dims {
        batch,
        rows,
        inner,
        columns,
    } = shape;

    let fused = CpuFeatures::detect().fma();
    let mut values = Vec::with_capacity(batch * rows * columns);
    for entry in 0..batch {
        for row in 0..rows {
            if columns == 1 && inner != 0 {
                // One output column is the tree, and its leaves are fused on every host.
                let terms: Vec<(f32, f32)> = (0..inner)
                    .map(|term| {
                        (
                            left[(entry * rows + row) * inner + term],
                            right[entry * inner + term],
                        )
                    })
                    .collect();
                values.push(contraction_support::contraction_tree(&terms).to_bits());
                continue;
            }

            for column in 0..columns {
                let mut accumulator = 0.0f32;
                for term in 0..inner {
                    let (first, second) = (
                        left[(entry * rows + row) * inner + term],
                        right[(entry * inner + term) * columns + column],
                    );
                    accumulator = if fused {
                        first.mul_add(second, accumulator)
                    } else {
                        accumulator + first * second
                    };
                }

                values.push(accumulator.to_bits());
            }
        }
    }

    values
}

/// Bit equality, except that two NaNs agree: the payload of a propagated NaN is not specified.
fn same(got: u32, want: u32) -> bool {
    got == want || (f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan())
}

fn assert_outputs(label: &str, output: &Tensor, expectation: (&[usize], &[u32])) {
    let (shape, want) = expectation;
    assert_eq!(output.shape(), shape, "{label}: shape");

    let actual = bits(output);
    assert_eq!(actual.len(), want.len(), "{label}: length");

    for (index, (&got, &want)) in actual.iter().zip(want).enumerate() {
        assert!(
            same(got, want),
            "{label}: element {index}: got {got:#010x}, expected {want:#010x}"
        );
    }
}

/// Runs one logical problem through `bmm` and the definition.
fn assert_problem(label: &str, shape: Dims, operands: [&[f32]; 2]) {
    let Dims {
        batch,
        rows,
        inner,
        columns,
    } = shape;
    let [left, right] = operands;

    let output = float_tensor(left, &[batch, rows, inner])
        .bmm(&float_tensor(right, &[batch, inner, columns]))
        .unwrap();

    assert_outputs(
        label,
        &output,
        (&[batch, rows, columns], &expected(shape, left, right)),
    );
}

#[test]
fn every_value_class_pair_matches_the_one_term_definition() {
    let classes: Vec<f32> = (0..SPECIAL.len()).map(special).collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            // Left [1, 10, 1] against right [1, 1, 10]: every left class times every right class.
            assert_problem("pairs", dims([1, 10, 1, 10]), [&classes, &classes]);

            // The same classes through a batch of two, the second rotated.
            let rotated: Vec<f32> = (0..10).map(|index| special(index + 3)).collect();
            let left: Vec<f32> = classes.iter().chain(&rotated).copied().collect();
            let right: Vec<f32> = rotated.iter().chain(&classes).copied().collect();
            assert_problem("batched pairs", dims([2, 10, 1, 10]), [&left, &right]);
        });
    }
}

#[test]
fn nan_infinity_and_zero_times_infinity_publish_the_ieee_result_of_the_chain() {
    type Case<'a> = (&'a [f32], &'a [f32], fn(f32) -> bool);

    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let cases: [Case<'_>; 7] = [
        (&[nan, 1.0], &[1.0, 1.0], f32::is_nan),
        (&[inf, 1.0], &[0.0, 1.0], f32::is_nan),
        (&[0.0, 1.0], &[inf, 1.0], f32::is_nan),
        (&[inf, 1.0], &[1.0, f32::NEG_INFINITY], f32::is_nan),
        (&[inf, 0.0], &[1.0, 1.0], |value| value == f32::INFINITY),
        (&[1.0, -2.0], &[1.0, inf], |value| {
            value == f32::NEG_INFINITY
        }),
        (&[f32::MAX, f32::MAX], &[2.0, 2.0], |value| {
            value == f32::INFINITY
        }),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (left, right, check) in cases {
                let output = float_tensor(left, &[1, 1, 2])
                    .bmm(&float_tensor(right, &[1, 2, 1]))
                    .unwrap();
                assert!(check(output.to_vec::<f32>().unwrap()[0]), "{left:?}");
            }

            // Overflow and underflow of one term (an underflowed negative product adds to +0).
            let (big, tiny) = (f32::from_bits(0x7f7f_ffff), f32::from_bits(1));
            let left = [big, -tiny, -big, tiny];
            let right = [2.0, 0.5, 0.25, 0.5];
            assert_problem("overflow", dims([1, 2, 2, 2]), [&left, &right]);

            let output = float_tensor(&left, &[1, 2, 2])
                .bmm(&float_tensor(&right, &[1, 2, 2]))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(output[0], f32::INFINITY);
            assert_eq!(output[2], f32::NEG_INFINITY);
        });
    }
}

/// Shape classes: empty batch, rows, columns and contraction, single elements, and
/// extents on both sides of the tile and team boundaries.
const SHAPES: [Dims; 14] = [
    dims([0, 3, 4, 5]),
    dims([2, 0, 4, 5]),
    dims([2, 3, 4, 0]),
    dims([2, 3, 0, 5]),
    dims([0, 0, 0, 0]),
    dims([1, 1, 1, 1]),
    dims([3, 1, 7, 1]),
    dims([2, 5, 3, 9]),
    dims([2, 6, 16, 16]),
    dims([2, 7, 17, 17]),
    dims([1, 33, 19, 31]),
    dims([3, 4, 256, 5]),
    dims([2, 3, 257, 4]),
    dims([1, 64, 48, 70]),
];

#[test]
fn shape_classes_match_the_definition_and_the_empty_contraction_is_positive_zero() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &shape) in SHAPES.iter().enumerate() {
                let left = finite(shape.batch * shape.rows * shape.inner, index as u32 + 1);
                let right = finite(shape.batch * shape.inner * shape.columns, index as u32 + 40);

                assert_problem(&format!("shape {index}"), shape, [&left, &right]);
            }

            // Over K = 0 every element is +0 whatever the other extents hold.
            let output = Tensor::zeros(&[2, 3, 0])
                .unwrap()
                .bmm(&Tensor::zeros(&[2, 0, 4]).unwrap())
                .unwrap();
            assert_eq!(output.shape(), &[2, 3, 4]);
            assert_eq!(bits(&output), vec![0; 24]);
        });
    }
}

#[test]
fn nonfinite_operands_in_longer_chains_match_the_definition() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &shape) in SHAPES.iter().enumerate() {
                let mut left = finite(shape.batch * shape.rows * shape.inner, index as u32 + 3);
                let mut right = finite(shape.batch * shape.inner * shape.columns, index as u32 + 9);

                for position in (0..left.len()).step_by(11) {
                    left[position] = special(position / 11);
                }

                for position in (0..right.len()).step_by(13) {
                    right[position] = special(position / 13 + 4);
                }

                assert_problem(&format!("nonfinite {index}"), shape, [&left, &right]);
            }
        });
    }
}

#[test]
fn transposed_offset_and_expanded_operands_read_in_logical_order() {
    let stored = finite(120, 5);
    let other = finite(120, 6);
    for runtime in runtimes() {
        runtime.enter(|| {
            // Operands stored [B, K, M] and [B, N, K], read through transposes.
            let (batch, rows, inner, columns) = (2, 5, 4, 3);

            let left = float_tensor(&stored[..batch * inner * rows], &[batch, inner, rows])
                .transpose(1, 2)
                .unwrap();
            let right = float_tensor(&other[..batch * columns * inner], &[batch, columns, inner])
                .transpose(1, 2)
                .unwrap();

            let logical_left: Vec<f32> = (0..batch * rows * inner)
                .map(|flat| {
                    let (entry, row, term) =
                        (flat / (rows * inner), flat / inner % rows, flat % inner);
                    stored[(entry * inner + term) * rows + row]
                })
                .collect();

            let logical_right: Vec<f32> = (0..batch * inner * columns)
                .map(|flat| {
                    let (entry, term, column) = (
                        flat / (inner * columns),
                        flat / columns % inner,
                        flat % columns,
                    );
                    other[(entry * columns + column) * inner + term]
                })
                .collect();

            let output = left.bmm(&right).unwrap();
            assert_outputs(
                "transposed",
                &output,
                (
                    &[batch, rows, columns],
                    &expected(
                        dims([batch, rows, inner, columns]),
                        &logical_left,
                        &logical_right,
                    ),
                ),
            );

            // A byte offset: both operands sliced from the middle of longer storage.
            let left = float_tensor(&stored, &[120])
                .slice(0, SliceRange::new(7, 7 + 2 * 3 * 4))
                .unwrap()
                .reshape(&[2, 3, 4])
                .unwrap();
            let right = float_tensor(&other, &[120])
                .slice(0, SliceRange::new(13, 13 + 2 * 4 * 5))
                .unwrap()
                .reshape(&[2, 4, 5])
                .unwrap();

            assert_outputs(
                "offset",
                &left.bmm(&right).unwrap(),
                (
                    &[2, 3, 5],
                    &expected(dims([2, 3, 4, 5]), &stored[7..31], &other[13..53]),
                ),
            );

            // A stride-zero batch on the left and a stride-zero row on the right.
            let shared = float_tensor(&stored[..12], &[1, 3, 4])
                .expand(&[4, 3, 4])
                .unwrap();
            let row = float_tensor(&other[..5], &[1, 1, 5])
                .expand(&[4, 4, 5])
                .unwrap();
            let logical_left: Vec<f32> = (0..48).map(|flat| stored[flat % 12]).collect();
            let logical_right: Vec<f32> = (0..80).map(|flat| other[flat % 5]).collect();

            assert_outputs(
                "expanded",
                &shared.bmm(&row).unwrap(),
                (
                    &[4, 3, 5],
                    &expected(dims([4, 3, 4, 5]), &logical_left, &logical_right),
                ),
            );

            // A permuted view of a batch-first tensor: [M, B, K] read as [B, M, K].
            let permuted = float_tensor(&stored[..24], &[3, 2, 4])
                .permute(&[1, 0, 2])
                .unwrap();

            let logical: Vec<f32> = (0..24)
                .map(|flat| {
                    let (entry, row, term) = (flat / 12, flat / 4 % 3, flat % 4);
                    stored[(row * 2 + entry) * 4 + term]
                })
                .collect();

            assert_outputs(
                "permuted",
                &permuted
                    .bmm(&float_tensor(&other[..40], &[2, 4, 5]))
                    .unwrap(),
                (
                    &[2, 3, 5],
                    &expected(dims([2, 3, 4, 5]), &logical, &other[..40]),
                ),
            );
        });
    }
}

#[test]
fn misuse_is_refused_by_kind() {
    let kind = |result: Result<Tensor, TensorError>| result.map(|_| ()).unwrap_err().kind();
    let left = float_tensor(&finite(24, 1), &[2, 3, 4]);
    let right = float_tensor(&finite(40, 2), &[2, 4, 5]);
    let matrix = float_tensor(&finite(12, 3), &[3, 4]);
    let scalar = Tensor::scalar(1.0f32).unwrap();

    // Shape: ranks other than three, batch mismatch (no broadcast, even from one), K mismatch.
    assert_eq!(kind(left.bmm(&matrix)), ErrorKind::Shape);
    assert_eq!(kind(matrix.bmm(&right)), ErrorKind::Shape);
    assert_eq!(kind(scalar.bmm(&scalar)), ErrorKind::Shape);
    assert_eq!(kind(left.bmm(&scalar)), ErrorKind::Shape);
    let rank_four = float_tensor(&finite(40, 4), &[1, 2, 4, 5]);
    assert_eq!(kind(left.bmm(&rank_four)), ErrorKind::Shape);
    let one_batch = float_tensor(&finite(20, 5), &[1, 4, 5]);
    assert_eq!(kind(left.bmm(&one_batch)), ErrorKind::Shape);
    let three_batches = float_tensor(&finite(60, 6), &[3, 4, 5]);
    assert_eq!(kind(left.bmm(&three_batches)), ErrorKind::Shape);
    let short = float_tensor(&finite(30, 7), &[2, 3, 5]);
    assert_eq!(kind(left.bmm(&short)), ErrorKind::Shape);
    assert_eq!(
        kind(
            Tensor::zeros(&[0, 3, 4])
                .unwrap()
                .bmm(&Tensor::zeros(&[1, 4, 5]).unwrap())
        ),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(
            Tensor::zeros(&[2, 3, 0])
                .unwrap()
                .bmm(&Tensor::zeros(&[2, 4, 5]).unwrap())
        ),
        ErrorKind::Shape
    );

    // Dtype: either operand not F32.
    let doubles = Tensor::from_slice(&[1.0f64; 20])
        .unwrap()
        .reshape(&[2, 2, 5])
        .unwrap();
    let integers = Tensor::from_slice(&[1i64; 24])
        .unwrap()
        .reshape(&[2, 3, 4])
        .unwrap();
    assert_eq!(kind(integers.bmm(&right)), ErrorKind::Dtype);
    assert_eq!(kind(left.bmm(&doubles)), ErrorKind::Dtype);

    // A refused call leaves the operands usable.
    assert_eq!(left.bmm(&right).unwrap().shape(), &[2, 3, 5]);
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let ones = float_tensor(&[1.0; 4], &[1, 4, 1]);
            let bad_index = Tensor::from_slice(&[0i64, 1, 2, 9]).unwrap();
            let good_index = Tensor::from_slice(&[3i64, 2, 1, 0]).unwrap();

            for operand in 0..2 {
                let bad = source.gather(0, &bad_index).unwrap();
                let outcome = if operand == 0 {
                    bad.reshape(&[1, 1, 4]).unwrap().bmm(&ones)
                } else {
                    float_tensor(&[1.0; 4], &[1, 1, 4]).bmm(&bad.reshape(&[1, 4, 1]).unwrap())
                }
                .and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            }

            let good = source
                .gather(0, &good_index)
                .unwrap()
                .reshape(&[1, 1, 4])
                .unwrap();
            let output = good
                .bmm(&float_tensor(&[1.0, 1.0, 0.5, 0.0], &[1, 4, 1]))
                .unwrap();

            assert_eq!(output.to_vec::<f32>().unwrap(), vec![8.0]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        });
    }
}
