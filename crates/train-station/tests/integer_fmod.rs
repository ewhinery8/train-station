//! Functional integer fmod: exact extents, deferred failure and observed portable schedules.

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

#[test]
fn every_integer_width_broadcasts_above_inline_rank_and_accepts_empty_results() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let left: Vec<$element> = (0..12).map(|index| (index + 5) as $element).collect();
            let right: Vec<$element> = (0..12).map(|index| (index % 3 + 2) as $element).collect();
            let dividend = Tensor::from_slice(&left).unwrap().reshape(&LEFT).unwrap();
            let divisor = Tensor::from_slice(&right).unwrap().reshape(&RIGHT).unwrap();

            let output = dividend.fmod(&divisor).unwrap();
            assert_eq!(output.shape(), RESULT);
            assert_eq!(output.dtype().identity(), dividend.dtype().identity());

            let expected: Vec<$element> = (0..72)
                .map(|position| left[source_index(position, &LEFT)] % right[source_index(position, &RIGHT)])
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
                let output = left.fmod(&right).unwrap();
                assert_eq!(output.shape(), result_shape);
                assert!(output.to_vec::<$element>().unwrap().is_empty());
            }

            let left = Tensor::from_slice(&[7 as $element, 8]).unwrap();
            let right = Tensor::from_slice(&[0 as $element, 0, 0]).unwrap();
            assert_eq!(left.fmod(&right).expect_err("shape before content").kind(), ErrorKind::Shape);
            assert_eq!(left.to_vec::<$element>().unwrap(), [7 as $element, 8]);
        })*};
    }
    widths!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn signed_remainders_keep_the_dividend_sign_and_minimum_over_minus_one_is_zero() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $element, -7, 7, -7, <$element>::MIN, <$element>::MAX]).unwrap();
            let right = Tensor::from_slice(&[3 as $element, 3, -3, -3, -1, <$element>::MIN]).unwrap();
            let output = left.fmod(&right).unwrap();
            assert_eq!(output.to_vec::<$element>().unwrap(), [1 as $element, -1, 1, -1, 0, <$element>::MAX]);
        })*};
    }
    widths!(i8, i16, i32, i64, i128);

    let left = Tensor::from_slice(&[(1i64 << 53) + 1, -(1i64 << 53) - 1]).unwrap();
    assert_eq!(
        left.fmod(&Tensor::scalar(2i64).unwrap())
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, -1]
    );

    let wide = Tensor::from_slice(&[u128::MAX, (1u128 << 127) + 1]).unwrap();
    assert_eq!(
        wide.fmod(&Tensor::scalar(2u128).unwrap())
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [1, 1]
    );
}

#[test]
fn zero_divisors_fail_at_evaluation_with_the_lowest_logical_index_and_recover() {
    macro_rules! widths {
        ($($element:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $element; 6]).unwrap().reshape(&[2, 3]).unwrap();
            let alias = left.clone();
            let divisor = Tensor::from_slice(&[2 as $element, 0, 2, 0, 2, 2])
                .unwrap().reshape(&[3, 2]).unwrap().transpose(0, 1).unwrap();

            let output = left.fmod(&divisor).expect("content failure is deferred");

            for _ in 0..2 {
                let error = output.to_vec::<$element>().expect_err("no partial output");
                assert_eq!(error.kind(), ErrorKind::Execution);
                assert!(error.to_string().contains("fmod: division by zero"), "{error}");
                // The transposed zeros are logical indices 3 and 4 (storage indices 1 and 3).
                assert!(error.to_string().ends_with("index 3"), "{error}");
            }

            assert_eq!(alias.to_vec::<$element>().unwrap(), [7 as $element; 6]);
            assert_eq!(divisor.to_vec::<$element>().unwrap(), [2 as $element, 2, 2, 0, 0, 2]);

            let recovery = left.fmod(&Tensor::scalar(3 as $element).unwrap()).unwrap();
            assert_eq!(recovery.to_vec::<$element>().unwrap(), [1 as $element; 6]);
            assert!(left.grad().is_none() && divisor.grad().is_none() && output.grad().is_none());
        })*};
    }
    widths!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn bool_refusal_promotion_and_integer_nondifferentiability_are_explicit() {
    let boolean = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    assert_eq!(
        boolean.fmod(&boolean).expect_err("no Bool fmod").kind(),
        ErrorKind::Dtype
    );

    let integer = Tensor::from_slice(&[-7i32, 7]).unwrap();
    assert_eq!(
        integer
            .clone()
            .requires_grad(true)
            .expect_err("integers have no derivative")
            .kind(),
        ErrorKind::Dtype
    );

    let output = integer.fmod(&Tensor::scalar(3i32).unwrap()).unwrap();
    assert_eq!(
        output.backward().expect_err("no gradient edge").kind(),
        ErrorKind::Gradient
    );
    assert!(output.grad().is_none() && integer.grad().is_none());

    let wide = integer
        .fmod(&Tensor::from_slice(&[3i64, -3]).unwrap())
        .unwrap();
    assert_eq!(wide.to_vec::<i64>().unwrap(), [-1, 1]);

    let float = integer
        .fmod(&Tensor::from_slice(&[3.0f32, -3.0]).unwrap())
        .unwrap();
    assert_eq!(float.to_vec::<f32>().unwrap(), [-1.0, 1.0]);

    let mixed = boolean
        .fmod(&Tensor::from_slice(&[2i32, 2]).unwrap())
        .unwrap();
    assert_eq!(mixed.to_vec::<i32>().unwrap(), [1, 0]);

    let no_rule = Tensor::from_slice(&[1u128])
        .unwrap()
        .fmod(&Tensor::from_slice(&[1i32]).unwrap());
    assert_eq!(
        no_rule.expect_err("no common dtype").kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn an_invalid_bool_broadcast_is_refused_before_the_dtype() {
    let left = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    let right = Tensor::from_slice(&[Bool(1); 3]).unwrap();
    assert_eq!(
        left.fmod(&right).expect_err("invalid broadcast").kind(),
        ErrorKind::Shape
    );
    assert_eq!(left.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
    assert!(left.grad().is_none() && right.grad().is_none());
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
                ("fmod_int_cpu_portable", "1.0.0"),
                (schedule, workers),
            ))
            .build()
            .unwrap();

        runtime.enter(|| {
            let count = 100_003;
            let values: Vec<i32> = (0..count).map(|index| (index % 31) as i32 - 15).collect();
            let left = Tensor::from_slice(&values).unwrap();
            let right = Tensor::from_slice(&vec![3i32; count]).unwrap();
            let output = left.fmod(&right).unwrap().to_vec::<i32>().unwrap();
            assert_eq!(
                output,
                values.iter().map(|value| value % 3).collect::<Vec<_>>()
            );

            let paths: Vec<_> = runtime
                .selected_paths()
                .into_iter()
                .filter(|path| path.name == "fmod_int_cpu_portable")
                .collect();
            assert_eq!(paths.len(), 1, "{paths:?}");
            assert_eq!(paths[0].workers(), workers);

            if let Some(baseline) = &baseline {
                assert_eq!(&output, baseline);
            } else {
                baseline = Some(output);
            }

            let mut zeros = vec![3i32; count];
            zeros[60_000] = 0;
            zeros[99_000] = 0;
            let error = left
                .fmod(&Tensor::from_slice(&zeros).unwrap())
                .unwrap()
                .to_vec::<i32>()
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(error.to_string().ends_with("index 60000"), "{error}");

            assert_eq!(
                left.fmod(&right).unwrap().to_vec::<i32>().unwrap().len(),
                count
            );
        });
    }
}
