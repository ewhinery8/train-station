//! Functional integer `div_floor`: exact extents, floor signs, the approved `MIN / -1 = MIN`
//! wrap, the lowest zero divisor in a broadcast result, Bool refusal and observed schedules.

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{Bool, BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

const LEFT: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

fn source_index(mut position: usize, shape: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;

    for (&result, &operand) in RESULT.iter().zip(shape).rev() {
        let coordinate = position % result;
        position /= result;
        if operand != 1 {
            index += coordinate * stride;
        }
        stride *= operand;
    }

    index
}

/// The independent floor quotient in `i128`: the truncated quotient minus one when the signs
/// differ and the division is inexact. `MIN / -1` wraps (the caller casts back to the width).
fn floor(left: i128, right: i128) -> i128 {
    if right == -1 {
        return left.wrapping_neg();
    }

    let quotient = left / right;

    if left % right != 0 && (left < 0) != (right < 0) {
        quotient - 1
    } else {
        quotient
    }
}

#[test]
fn every_integer_width_broadcasts_above_inline_rank_and_accepts_empty_results() {
    macro_rules! widths {
        ($($element:ty => $signed:expr),*) => {$({
            // Signed widths mix both signs (floor and truncation differ); unsigned stay positive.
            let left: Vec<$element> = (0..12)
                .map(|index| (if $signed { index - 6 } else { index + 5 }) as $element)
                .collect();
            let right: Vec<$element> = (0..12)
                .map(|index| ((index % 3 + 2) * if $signed && index % 2 == 1 { -1 } else { 1 }) as $element)
                .collect();
            let dividend = Tensor::from_slice(&left).unwrap().reshape(&LEFT).unwrap();
            let divisor = Tensor::from_slice(&right).unwrap().reshape(&RIGHT).unwrap();

            let output = dividend.div_floor(&divisor).unwrap();
            assert_eq!(output.shape(), RESULT);
            assert_eq!(output.dtype().identity(), dividend.dtype().identity());

            let expected: Vec<$element> = (0..72)
                .map(|position| {
                    floor(
                        left[source_index(position, &LEFT)] as i128,
                        right[source_index(position, &RIGHT)] as i128,
                    ) as $element
                })
                .collect();
            assert_eq!(output.to_vec::<$element>().unwrap(), expected);

            for (left_shape, right_shape, result_shape) in [
                (&[0][..], &[1][..], &[0][..]),
                (&[2, 0], &[2, 1], &[2, 0]),
                (&[0, 3], &[1, 3], &[0, 3]),
                (&[], &[0, 2], &[0, 2]),
            ] {
                let left = Tensor::from_slice(&vec![7 as $element; left_shape.iter().product()])
                    .unwrap().reshape(left_shape).unwrap();
                // An empty result never reads the zero divisors.
                let right = Tensor::from_slice(&vec![0 as $element; right_shape.iter().product()])
                    .unwrap().reshape(right_shape).unwrap();
                let output = left.div_floor(&right).unwrap();
                assert_eq!(output.shape(), result_shape);
                assert!(output.to_vec::<$element>().unwrap().is_empty());
            }

            let left = Tensor::from_slice(&[7 as $element, 8]).unwrap();
            let right = Tensor::from_slice(&[1 as $element, 1, 1]).unwrap();
            assert_eq!(left.div_floor(&right).expect_err("shape before content").kind(), ErrorKind::Shape);
            assert_eq!(left.to_vec::<$element>().unwrap(), [7 as $element, 8]);

            // Recovery: the refused call leaves the operands usable.
            let recovery = left.div_floor(&Tensor::scalar(2 as $element).unwrap()).unwrap();
            assert_eq!(recovery.to_vec::<$element>().unwrap(), [3 as $element, 4]);
        })*};
    }
    widths!(i8 => true, u8 => false, i16 => true, u16 => false, i32 => true, u32 => false,
        i64 => true, u64 => false, i128 => true, u128 => false);
}

#[test]
fn signed_quotients_round_toward_negative_infinity_and_minimum_over_minus_one_wraps() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let left = Tensor::from_slice(&[
                7 as $element, -7, 7, -7, 6, -6, -6, 5, 0, -1, <$element>::MIN, <$element>::MAX,
            ]).unwrap();
            let right = Tensor::from_slice(&[
                2 as $element, 2, -2, -2, -3, 3, 4, -5, 5, <$element>::MAX, -1, <$element>::MIN,
            ]).unwrap();

            let output = left.div_floor(&right).unwrap();
            assert_eq!(
                output.to_vec::<$element>().unwrap(),
                [3 as $element, -4, -4, 3, -2, -2, -2, -1, 0, -1, <$element>::MIN, -1]
            );

            // The same pair through the exact-division operator route stays the floor.
            let single = Tensor::from_slice(&[<$element>::MIN]).unwrap()
                .div_floor(&Tensor::scalar(-1 as $element).unwrap()).unwrap();
            assert_eq!(single.to_vec::<$element>().unwrap(), [<$element>::MIN]);
        })*};
    }
    widths!(i8, i16, i32, i64, i128);

    let wide = Tensor::from_slice(&[(1i64 << 53) + 1, -(1i64 << 53) - 1]).unwrap();
    assert_eq!(
        wide.div_floor(&Tensor::scalar(2i64).unwrap())
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1i64 << 52, -(1i64 << 52) - 1]
    );

    let top = Tensor::from_slice(&[u128::MAX, (1u128 << 127) + 1]).unwrap();
    assert_eq!(
        top.div_floor(&Tensor::scalar(2u128).unwrap())
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [u128::MAX / 2, 1u128 << 126]
    );
}

#[test]
fn minimum_over_minus_one_is_planted_in_a_rank_nine_broadcast_result() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let mut left: Vec<$element> = (0..12).map(|index| (index + 5) as $element).collect();
            let mut right: Vec<$element> = (0..12).map(|index| (index % 3 + 2) as $element).collect();

            // Storage 9 and 5 meet at logical result position 47.
            left[9] = <$element>::MIN;
            right[5] = -1;

            let dividend = Tensor::from_slice(&left).unwrap().reshape(&LEFT).unwrap();
            let divisor = Tensor::from_slice(&right).unwrap().reshape(&RIGHT).unwrap();

            let output = dividend.div_floor(&divisor).unwrap().to_vec::<$element>().unwrap();
            assert_eq!(output.len(), 72);
            assert_eq!(output[47], <$element>::MIN);

            for (position, value) in output.iter().enumerate() {
                let want = floor(
                    left[source_index(position, &LEFT)] as i128,
                    right[source_index(position, &RIGHT)] as i128,
                ) as $element;
                assert_eq!(*value, want, "{} position {position}", stringify!($element));
            }
        })*};
    }
    widths!(i8, i16, i32, i64, i128);
}

#[test]
fn zero_divisors_fail_at_evaluation_with_the_lowest_logical_index_and_recover() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let left: Vec<$element> = (0..12).map(|index| (index + 5) as $element).collect();
            let mut right: Vec<$element> = (0..12).map(|index| (index % 3 + 2) as $element).collect();

            // Storage 7 and 3 fail at logical positions 19 and 3 of the rank-nine result.
            right[7] = 0;
            right[3] = 0;

            let dividend = Tensor::from_slice(&left).unwrap().reshape(&LEFT).unwrap();
            let alias = dividend.clone();
            let divisor = Tensor::from_slice(&right).unwrap().reshape(&RIGHT).unwrap();

            let output = dividend.div_floor(&divisor).expect("content failure is deferred");

            for _ in 0..2 {
                let error = output.to_vec::<$element>().expect_err("no partial output");
                assert_eq!(error.kind(), ErrorKind::Execution);
                assert!(error.to_string().contains("div_floor: division by zero"), "{error}");
                assert!(error.to_string().ends_with("index 3"), "{error}");
            }

            assert_eq!(alias.to_vec::<$element>().unwrap(), left);
            assert_eq!(divisor.to_vec::<$element>().unwrap(), right);

            let recovery = dividend.div_floor(&Tensor::scalar(2 as $element).unwrap()).unwrap();
            assert_eq!(recovery.shape(), LEFT);
            assert!(dividend.grad().is_none() && divisor.grad().is_none() && output.grad().is_none());
        })*};
    }
    widths!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn bool_refusal_promotion_and_integer_nondifferentiability_are_explicit() {
    let boolean = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    assert_eq!(
        boolean
            .div_floor(&boolean)
            .expect_err("no Bool div_floor")
            .kind(),
        ErrorKind::Dtype
    );

    // The broadcast is checked before the dtype.
    let longer = Tensor::from_slice(&[Bool(1); 3]).unwrap();
    assert_eq!(
        boolean
            .div_floor(&longer)
            .expect_err("invalid broadcast")
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(boolean.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);

    let integer = Tensor::from_slice(&[-7i32, 7]).unwrap();
    assert_eq!(
        integer
            .clone()
            .requires_grad(true)
            .expect_err("integers have no derivative")
            .kind(),
        ErrorKind::Dtype
    );

    let output = integer.div_floor(&Tensor::scalar(3i32).unwrap()).unwrap();
    assert_eq!(output.to_vec::<i32>().unwrap(), [-3, 2]);
    assert_eq!(
        output.backward().expect_err("no gradient edge").kind(),
        ErrorKind::Gradient
    );
    assert!(output.grad().is_none() && integer.grad().is_none());

    let wide = integer
        .div_floor(&Tensor::from_slice(&[3i64, -3]).unwrap())
        .unwrap();
    assert_eq!(wide.to_vec::<i64>().unwrap(), [-3, -3]);

    let mixed = boolean
        .div_floor(&Tensor::from_slice(&[2i32, 2]).unwrap())
        .unwrap();
    assert_eq!(mixed.to_vec::<i32>().unwrap(), [0, 0]);

    let no_rule = Tensor::from_slice(&[1u128])
        .unwrap()
        .div_floor(&Tensor::from_slice(&[1i32]).unwrap());
    assert_eq!(
        no_rule.expect_err("no common dtype").kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn forced_portable_schedules_are_observed_and_agree_on_values_and_failures() {
    let mut schedules = vec![("serial-scalar-cleanup", 1)];
    if cfg!(feature = "parallel") {
        // A three-core host (a macOS ARM64 runner) grants no team of four.
        let probe = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .build()
            .unwrap();
        let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client());
        schedules.extend(
            [("team2-scalar-cleanup", 2), ("team4-scalar-cleanup", 4)]
                .into_iter()
                .filter(|&(_, workers)| workers as usize <= granted),
        );
    }

    let mut baseline = None;
    for (schedule, workers) in schedules {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_trace_limit(16)
            .dispatch_mode(DispatchMode::force_schedule(
                ("div_floor_int_cpu_portable", "1.0.0"),
                (schedule, workers),
            ))
            .build()
            .unwrap();

        runtime.enter(|| {
            let count = 100_003;
            let values: Vec<i32> = (0..count).map(|index| (index % 31) as i32 - 15).collect();
            let left = Tensor::from_slice(&values).unwrap();
            let right = Tensor::from_slice(&vec![-4i32; count]).unwrap();

            let output = left.div_floor(&right).unwrap().to_vec::<i32>().unwrap();
            assert_eq!(
                output,
                values
                    .iter()
                    .map(|value| floor(i128::from(*value), -4) as i32)
                    .collect::<Vec<_>>()
            );

            let paths: Vec<_> = runtime
                .selected_paths()
                .into_iter()
                .filter(|path| path.name == "div_floor_int_cpu_portable")
                .collect();
            assert_eq!(paths.len(), 1, "{paths:?}");
            assert_eq!(paths[0].workers(), workers);

            if let Some(baseline) = &baseline {
                assert_eq!(&output, baseline);
            } else {
                baseline = Some(output);
            }

            let mut zeros = vec![-4i32; count];
            zeros[60_000] = 0;
            zeros[99_000] = 0;
            let error = left
                .div_floor(&Tensor::from_slice(&zeros).unwrap())
                .unwrap()
                .to_vec::<i32>()
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(error.to_string().ends_with("index 60000"), "{error}");

            assert_eq!(
                left.div_floor(&right)
                    .unwrap()
                    .to_vec::<i32>()
                    .unwrap()
                    .len(),
                count
            );
        });
    }
}
