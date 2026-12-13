//! Numeric cast contracts: exact range edges of float to integer, mode rules, the lowest
//! failing index across block tails and worker partitions, and the absence of gradient edges.
//! Every expectation is a literal worked out from the rule, not computed by the code under test.

use super::super::{CastMode, CastOptions};
use crate::dtype::{
    BOOL_DTYPE, Bool, Dtype, Element, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE,
    I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::ops::shared::tests::test_support::forced as forced_runtime;
use crate::tensor::Tensor;

fn convert<S: Element, D: Element>(
    values: &[S],
    dtype: &Dtype,
    mode: CastMode,
) -> Result<Vec<D>, TensorError> {
    Tensor::from_slice(values)?
        .cast_with(dtype, CastOptions { mode })?
        .to_vec::<D>()
}

fn assert_execution_error<D: Element + std::fmt::Debug>(result: Result<Vec<D>, TensorError>) {
    let error = result.expect_err("the mode rejects this value");
    assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
}

use CastMode::{Exact, Saturate, Truncate};

#[test]
fn exact_rejects_a_fraction_and_names_the_lowest_index() {
    let error = convert::<f32, i32>(&[1.0, 2.0, 1.5, 3.5], &I32_DTYPE, Exact).expect_err("1.5");
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.to_string().contains("index 2"), "{error}");
    assert_eq!(
        convert::<f32, i32>(&[1.5, -1.5, 2.9], &I32_DTYPE, Truncate).unwrap(),
        [1, -1, 2]
    );
}

#[test]
fn float_to_integer_edges_use_exact_powers_of_two() {
    // 2^31 - 128 is the largest F32 below 2^31; 2^31 itself is out of range for I32.
    assert_eq!(
        convert::<f32, i32>(&[2147483520.0], &I32_DTYPE, Exact).unwrap(),
        [2_147_483_520]
    );
    for mode in [Exact, Truncate] {
        assert_execution_error(convert::<f32, i32>(&[2147483648.0], &I32_DTYPE, mode));
    }
    assert_eq!(
        convert::<f32, i32>(&[2147483648.0, -2147483648.0], &I32_DTYPE, Saturate).unwrap(),
        [i32::MAX, i32::MIN]
    );
    assert_eq!(
        convert::<f32, i32>(&[-2147483648.0], &I32_DTYPE, Exact).unwrap(),
        [i32::MIN]
    );
    assert_execution_error(convert::<f32, i32>(&[-2147483904.0], &I32_DTYPE, Truncate));
    // F64 to I64: 2^63 - 1024 is the largest F64 below 2^63.
    assert_eq!(
        convert::<f64, i64>(
            &[9223372036854774784.0, -9223372036854775808.0],
            &I64_DTYPE,
            Exact
        )
        .unwrap(),
        [9_223_372_036_854_774_784, i64::MIN]
    );
    assert_execution_error(convert::<f64, i64>(
        &[9223372036854775808.0],
        &I64_DTYPE,
        Exact,
    ));
    // U64: 2^64 - 2048 is the largest F64 below 2^64; 2^64 is out.
    assert_eq!(
        convert::<f64, u64>(&[18446744073709549568.0], &U64_DTYPE, Exact).unwrap(),
        [18_446_744_073_709_549_568]
    );
    assert_execution_error(convert::<f64, u64>(
        &[18446744073709551616.0],
        &U64_DTYPE,
        Truncate,
    ));
    assert_execution_error(convert::<f32, u64>(
        &[18446744073709551616.0],
        &U64_DTYPE,
        Exact,
    ));
    // 128-bit limits: -2^127 is an I128, 2^127 is not; 2^128 is not a U128.
    assert_eq!(
        convert::<f64, i128>(
            &[-170141183460469231731687303715884105728.0],
            &I128_DTYPE,
            Exact
        )
        .unwrap(),
        [i128::MIN]
    );
    assert_execution_error(convert::<f64, i128>(
        &[170141183460469231731687303715884105728.0],
        &I128_DTYPE,
        Exact,
    ));
    assert_execution_error(convert::<f64, u128>(
        &[340282366920938463463374607431768211456.0],
        &U128_DTYPE,
        Truncate,
    ));
    assert_eq!(
        convert::<f32, u128>(
            &[340282346638528859811704183484516925440.0],
            &U128_DTYPE,
            Exact
        )
        .unwrap(),
        [340_282_346_638_528_859_811_704_183_484_516_925_440]
    );
}

#[test]
fn truncate_drops_the_fraction_and_rejects_what_is_out_of_range() {
    assert_eq!(
        convert::<f32, u8>(&[-0.9, -0.0, 255.9], &U8_DTYPE, Truncate).unwrap(),
        [0, 0, 255]
    );
    assert_execution_error(convert::<f32, u8>(&[-1.0], &U8_DTYPE, Truncate));
    assert_execution_error(convert::<f32, u8>(&[256.0], &U8_DTYPE, Truncate));
    assert_execution_error(convert::<f32, u8>(&[-0.9], &U8_DTYPE, Exact));
    assert_execution_error(convert::<f32, i8>(&[127.5], &I8_DTYPE, Exact));
    assert_eq!(
        convert::<f32, i8>(&[127.5, -128.9], &I8_DTYPE, Truncate).unwrap(),
        [127, -128]
    );
    assert_execution_error(convert::<f32, i8>(&[-129.0], &I8_DTYPE, Truncate));
    assert_execution_error(convert::<f64, i32>(&[-2147483649.0], &I32_DTYPE, Truncate));
    assert_eq!(
        convert::<f64, i32>(&[-2147483648.9], &I32_DTYPE, Truncate).unwrap(),
        [i32::MIN]
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_execution_error(convert::<f32, i16>(&[value], &I16_DTYPE, Exact));
        assert_execution_error(convert::<f32, i16>(&[value], &I16_DTYPE, Truncate));
    }
    assert_eq!(
        convert::<f32, i16>(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            &I16_DTYPE,
            Saturate
        )
        .unwrap(),
        [0, i16::MAX, i16::MIN]
    );
}

#[test]
fn integer_conversions_follow_the_mode() {
    assert_eq!(
        convert::<i32, u8>(&[300, -1, 7], &U8_DTYPE, Truncate).unwrap(),
        [44, 255, 7]
    );
    assert_eq!(
        convert::<i32, u8>(&[300, -1, 7], &U8_DTYPE, Saturate).unwrap(),
        [255, 0, 7]
    );
    assert_execution_error(convert::<i32, u8>(&[7, 300], &U8_DTYPE, Exact));
    assert_execution_error(convert::<i64, u64>(&[-1], &U64_DTYPE, Exact));
    assert_execution_error(convert::<u64, i64>(&[1 << 63], &I64_DTYPE, Exact));
    assert_eq!(
        convert::<u64, i64>(&[1 << 63], &I64_DTYPE, Truncate).unwrap(),
        [i64::MIN]
    );
    assert_eq!(
        convert::<u64, i64>(&[u64::MAX], &I64_DTYPE, Saturate).unwrap(),
        [i64::MAX]
    );
    assert_eq!(
        convert::<i8, i128>(&[-5], &I128_DTYPE, Exact).unwrap(),
        [-5]
    );
    assert_execution_error(convert::<i8, u128>(&[-5], &U128_DTYPE, Exact));
    assert_eq!(
        convert::<i8, u128>(&[-5], &U128_DTYPE, Truncate).unwrap(),
        [u128::MAX - 4]
    );
    assert_eq!(
        convert::<u32, u16>(&[65_536 + 9], &U16_DTYPE, Truncate).unwrap(),
        [9]
    );
}

#[test]
fn floats_convert_to_nearest_even_and_only_u128_overflows() {
    assert_eq!(
        convert::<i32, f32>(&[16_777_217], &F32_DTYPE, Exact).unwrap(),
        [16_777_216.0]
    );
    assert_eq!(
        convert::<i32, f32>(&[16_777_219], &F32_DTYPE, Exact).unwrap(),
        [16_777_220.0]
    );
    assert_eq!(
        convert::<u128, f32>(&[u128::MAX], &F32_DTYPE, Exact).unwrap(),
        [f32::INFINITY]
    );
    assert_eq!(
        convert::<i128, f32>(&[i128::MAX], &F32_DTYPE, Exact).unwrap(),
        [170_141_183_460_469_231_731_687_303_715_884_105_728.0]
    );
    assert_eq!(
        convert::<i64, f64>(&[(1 << 53) + 1], &F64_DTYPE, Exact).unwrap(),
        [9_007_199_254_740_992.0]
    );
    assert_eq!(
        convert::<Bool, f64>(&[Bool(1), Bool(0)], &F64_DTYPE, Exact).unwrap(),
        [1.0, 0.0]
    );
}

#[test]
fn bool_targets_demand_zero_or_one_unless_the_mode_tests_nonzero() {
    let flags = |values: &[f32], mode| convert::<f32, Bool>(values, &BOOL_DTYPE, mode);
    assert_eq!(
        flags(&[0.0, -0.0, 1.0], Exact).unwrap(),
        [Bool(0), Bool(0), Bool(1)]
    );
    assert_execution_error(flags(&[0.5], Exact));
    assert_execution_error(flags(&[f32::NAN], Exact));
    assert_eq!(
        flags(&[0.5, f32::NAN, 0.0, -2.0], Truncate).unwrap(),
        [Bool(1), Bool(1), Bool(0), Bool(1)]
    );
    assert_eq!(
        convert::<i16, Bool>(&[0, 1], &BOOL_DTYPE, Exact).unwrap(),
        [Bool(0), Bool(1)]
    );
    assert_execution_error(convert::<i16, Bool>(&[2], &BOOL_DTYPE, Exact));
    assert_execution_error(convert::<i16, Bool>(&[-1], &BOOL_DTYPE, Exact));
    assert_eq!(
        convert::<u16, Bool>(&[2, 0], &BOOL_DTYPE, Saturate).unwrap(),
        [Bool(1), Bool(0)]
    );
    assert_eq!(
        convert::<Bool, u16>(&[Bool(1)], &U16_DTYPE, Exact).unwrap(),
        [1]
    );
}

/// Runs `body` under the forced schedule on a runtime capped at four workers (as every forced
/// team test is). A team is granted when the shared executor has idle workers and concurrent
/// tests can hold them, so an ineligible grant is retried until given; the schedule always runs
/// before the caller's assertions do.
fn forced<T>(
    schedule: &str,
    workers: u32,
    body: impl Fn() -> Result<T, TensorError>,
) -> Result<T, TensorError> {
    let runtime = forced_runtime("cast_cpu_portable", schedule, workers);
    let mut outcome = runtime.enter(&body);
    for _ in 0..200 {
        if !outcome
            .as_ref()
            .is_err_and(|error| error.to_string().contains("ineligible"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        outcome = runtime.enter(&body);
    }
    outcome
}

#[test]
fn a_late_failure_reports_the_lowest_index_for_every_tail_and_worker_count() {
    // 2049 elements are two 1024-element blocks and a tail of one.
    let mut late: Vec<f32> = (0..2049).map(|index| index as f32).collect();
    late[2048] = 0.5;
    let error = convert::<f32, i32>(&late, &I32_DTYPE, Exact).expect_err("tail element");
    assert!(error.to_string().contains("index 2048"), "{error}");

    // 40_000 elements over two workers: the second worker owns 20_000.. and holds the first
    // two failures in the ranges' order; the first worker's range is clean.
    let mut values: Vec<f32> = (0..40_000).map(|index| index as f32).collect();
    values[31_000] = f32::NAN;
    values[25_000] = 1.5;
    values[39_999] = f32::INFINITY;

    for (schedule, workers) in [("serial-scalar-cleanup", 1), ("team2-scalar-cleanup", 2)] {
        if workers > 1 && !cfg!(feature = "parallel") {
            continue;
        }
        let error = forced(schedule, workers, || {
            convert::<f32, i32>(&values, &I32_DTYPE, Exact)
        })
        .expect_err("three bad values");
        assert!(
            error.to_string().contains("index 25000"),
            "{schedule}: {error}"
        );
    }

    let (schedule, workers) = if cfg!(feature = "parallel") {
        ("team2-scalar-cleanup", 2)
    } else {
        ("serial-scalar-cleanup", 1)
    };

    // Only the last worker's range fails, at its last element.
    let mut last: Vec<f32> = (0..40_000).map(|index| index as f32).collect();
    last[39_999] = -1.0;
    let error = forced(schedule, workers, || {
        convert::<f32, u32>(&last, &U32_DTYPE, Exact)
    })
    .expect_err("last element");
    assert!(error.to_string().contains("index 39999"), "{error}");

    // The same values convert once the bad one is repaired: nothing was left published.
    last[39_999] = 3.0;
    let good = forced(schedule, workers, || {
        convert::<f32, u32>(&last, &U32_DTYPE, Exact)
    })
    .expect("repaired");
    assert_eq!(good[39_999], 3);
}

#[test]
fn a_strided_source_converts_in_logical_order_and_fails_at_its_logical_index() {
    let matrix = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.5]).unwrap();
    let transposed = matrix.reshape(&[2, 3]).unwrap().transpose(0, 1).unwrap();

    let error = transposed
        .cast(&I16_DTYPE)
        .unwrap()
        .to_vec::<i16>()
        .expect_err("6.5");

    // The logical order is 1, 4, 2, 5, 3, 6.5.
    assert!(error.to_string().contains("index 5"), "{error}");

    let truncated = transposed
        .cast_with(&I16_DTYPE, CastOptions { mode: Truncate })
        .unwrap();
    assert_eq!(truncated.to_vec::<i16>().unwrap(), [1, 4, 2, 5, 3, 6]);

    let wide: Vec<f32> = (0..3000).map(|index| index as f32).collect();
    let tall = Tensor::from_slice(&wide)
        .unwrap()
        .reshape(&[1000, 3])
        .unwrap();
    let flipped = tall.transpose(0, 1).unwrap().cast(&U128_DTYPE).unwrap();
    let values = flipped.to_vec::<u128>().unwrap();

    assert_eq!(
        (values[0], values[1], values[1000], values[2999]),
        (0, 3, 1, 2999)
    );
}

#[test]
fn a_tracked_float_cast_to_an_integer_has_no_gradient_edge() {
    let leaf = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert!(leaf.track().is_some());

    for dtype in [&I32_DTYPE, &BOOL_DTYPE, &U128_DTYPE] {
        let converted = leaf
            .cast_with(dtype, CastOptions { mode: Saturate })
            .unwrap();
        assert!(converted.track().is_none(), "{}", dtype.identity().name);
    }

    assert!(leaf.cast(&F64_DTYPE).unwrap().track().is_some());
}

#[test]
fn a_float_with_an_integer_promotes_the_integer_and_keeps_one_gradient_edge() {
    let leaf = Tensor::from_slice(&[1.5f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let counts = Tensor::from_slice(&[3i64, -4]).unwrap();

    for sum in [leaf.add(&counts).unwrap(), counts.add(&leaf).unwrap()] {
        assert_eq!(sum.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(sum.to_vec::<f32>().unwrap(), [4.5, -2.0]);
    }

    let total = leaf.add(&counts).unwrap().sum().unwrap();
    total.backward().unwrap();
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);

    let wide = Tensor::from_slice(&[u128::MAX]).unwrap();
    let mixed = Tensor::from_slice(&[1.0f32]).unwrap().add(&wide).unwrap();
    assert_eq!(mixed.to_vec::<f32>().unwrap(), [f32::INFINITY]);
}
