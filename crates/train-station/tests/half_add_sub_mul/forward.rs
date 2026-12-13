//! Out-of-place consumers: worker-budget invariance and Bool operands.

use train_station::runtime::CpuExecutionOptions;
use train_station::{BOOL_DTYPE, BuiltinCpuProvider, Runtime, Tensor};

use crate::common::{HALVES, Update, bits, half, spectrum};

fn runtime(workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// A worker budget of one and four give bit for bit the same result over a tail-bearing tensor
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

        for update in Update::ALL {
            let wanted = bits(&update.staged((&first, &second), dtype));
            for workers in [1, 4] {
                runtime(workers).enter(|| {
                    let actual = update.out_of_place(&first, &second);
                    assert_eq!(
                        bits(&actual),
                        wanted,
                        "{update:?}/{workers}/{}",
                        dtype.name()
                    );

                    let mut target = first.clone();
                    update.in_place(&mut target, &second).unwrap();
                    assert_eq!(bits(&target), wanted, "{update:?}/{workers}/in place");
                });
            }
        }
    }
}

/// A Bool operand is accepted by `add` and `mul` and refused by `sub`, in both orders, without
/// changing the half; the result is the half.
#[test]
fn a_bool_operand_gives_the_half_for_add_and_mul_and_is_refused_by_sub() {
    for dtype in HALVES {
        let values = half(&[1.5, -2.0, 0.0], &[3], dtype);
        let flags = Tensor::from_slice(&[1.0_f32, 0.0, 1.0])
            .unwrap()
            .cast(&BOOL_DTYPE)
            .unwrap();

        assert_eq!(flags.dtype().identity(), BOOL_DTYPE.identity());

        for (first, second) in [(&values, &flags), (&flags, &values)] {
            for update in [Update::Add, Update::Mul] {
                let result = update.out_of_place(first, second);
                assert_eq!(result.dtype().identity(), dtype.identity());
            }
        }

        assert!(values.sub(&flags).is_err());
        assert!(flags.sub(&values).is_err());
    }
}
