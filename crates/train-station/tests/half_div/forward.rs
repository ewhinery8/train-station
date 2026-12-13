//! Out-of-place quotient classes, worker-budget invariance and Bool operands.

use train_station::runtime::CpuExecutionOptions;
use train_station::{BOOL_DTYPE, BuiltinCpuProvider, Runtime, Tensor};

use crate::common::{
    HALVES, bits, f32_values, half, is_f16, largest, smallest, spectrum, staged, words,
};

/// The class of each quotient: the largest finite half over one half overflows to a signed
/// infinity and over one is itself; a divisor of zero gives a signed infinity or NaN (signed
/// zero divisors included); the smallest subnormal over two ties to the even neighbour, a signed
/// zero, and over a half is a subnormal; the smallest normal over four is a subnormal.
#[test]
fn quotients_at_the_overflow_underflow_and_zero_divisor_boundaries() {
    for dtype in HALVES {
        let max = largest(dtype);
        let tiny = smallest(dtype);
        let normal = if is_f16(dtype) {
            2.0_f32.powi(-14)
        } else {
            2.0_f32.powi(-126)
        };

        let cases = [
            (max, 0.5, f32::INFINITY),
            (-max, 0.5, f32::NEG_INFINITY),
            (max, 1.0, max),
            (max, -2.0, -0.5 * max),
            (tiny, 2.0, 0.0),
            (-tiny, 2.0, -0.0),
            (3.0 * tiny, 2.0, 2.0 * tiny),
            (tiny, 0.5, 2.0 * tiny),
            (normal, 4.0, normal / 4.0),
            (1.0, 0.0, f32::INFINITY),
            (1.0, -0.0, f32::NEG_INFINITY),
            (-1.0, 0.0, f32::NEG_INFINITY),
            (0.0, 0.0, f32::NAN),
            (-0.0, 0.0, f32::NAN),
            (f32::INFINITY, f32::INFINITY, f32::NAN),
            (0.0, -2.0, -0.0),
        ];

        let first: Vec<f32> = cases.iter().map(|case| case.0).collect();
        let second: Vec<f32> = cases.iter().map(|case| case.1).collect();
        let count = cases.len();
        let (first, second) = (
            half(&first, &[count], dtype),
            half(&second, &[count], dtype),
        );

        let quotient = first.div(&second).unwrap();
        let mut in_place = first.clone();
        in_place.div_(&second).unwrap();
        for (index, ((value, case), update)) in f32_values(&quotient)
            .into_iter()
            .zip(cases)
            .zip(f32_values(&in_place))
            .enumerate()
        {
            let wanted = case.2;
            let same = (value.is_nan() && wanted.is_nan())
                || (value == wanted && value.is_sign_negative() == wanted.is_sign_negative());

            assert!(
                same,
                "{}/{index}: {} / {} = {value}",
                dtype.name(),
                case.0,
                case.1
            );
            assert_eq!(
                update.to_bits(),
                value.to_bits(),
                "{}/{index}",
                dtype.name()
            );
        }
    }
}

fn runtime(workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// A worker budget of one and four give bit for bit the same quotient over a tail-bearing tensor
/// large enough to be split, the same as the staged F32 expectation, forward and in place.
#[test]
fn worker_budgets_of_one_and_four_agree_bitwise_with_the_staged_result() {
    const COUNT: usize = (1 << 20) + 37;
    for dtype in HALVES {
        let pattern = spectrum(dtype);
        let fill = |step: usize| -> Vec<f32> {
            (0..COUNT)
                .map(|index| pattern[(index * step) % pattern.len()])
                .collect()
        };

        let (first, second) = (
            half(&fill(1), &[COUNT], dtype),
            half(&fill(5), &[COUNT], dtype),
        );
        let wanted = bits(&staged(&first, &second, dtype));

        for workers in [1, 4] {
            let runtime = runtime(workers);

            runtime.enter(|| {
                // Operands belong to the runtime whose budget this test exercises.
                let first = half(&fill(1), &[COUNT], dtype);
                let second = half(&fill(5), &[COUNT], dtype);
                first.eval().unwrap();
                second.eval().unwrap();

                runtime.clear_selected_paths();
                let actual = first.div(&second).unwrap();
                assert_eq!(bits(&actual), wanted, "{workers}/{}", dtype.name());

                let mut target = first.clone();
                target.div_(&second).unwrap();
                assert_eq!(bits(&target), wanted, "{workers}/in place");
            });

            let paths = runtime.selected_paths();
            assert_eq!(paths.len(), 2);
            assert!(paths.iter().all(|path| path.workers() <= workers));
        }
    }
}

/// A Bool divisor and a Bool dividend give the half, in both orders, without changing the half.
#[test]
fn a_bool_operand_gives_the_half() {
    for dtype in HALVES {
        let values = half(&[1.5, -2.0, 0.0], &[3], dtype);
        let flags = Tensor::from_slice(&[1.0_f32, 0.0, 1.0])
            .unwrap()
            .cast(&BOOL_DTYPE)
            .unwrap();

        for (first, second) in [(&values, &flags), (&flags, &values)] {
            assert_eq!(
                first.div(second).unwrap().dtype().identity(),
                dtype.identity()
            );
        }

        // `x / false` is the IEEE quotient by zero; `0 / true` is zero.
        assert_eq!(
            words(&f32_values(&values.div(&flags).unwrap())),
            words(&[1.5, f32::NEG_INFINITY, 0.0])
        );
    }
}
