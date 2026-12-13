//! Forced schedules exercise the public contractions against an untiled wrapping reference.

use std::fmt::Debug;
use std::sync::Arc;

use crate::dtype::Element;
use crate::kernel::{DispatchMode, IsaLane};
use crate::ops::shared::int::engine::IntElement;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, CpuThreading, Runtime};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Product {
    Matmul,
    Bmm,
    Linear,
}

impl Product {
    #[inline]
    const fn kernel(self) -> &'static str {
        match self {
            Self::Matmul => "matmul_int_cpu_portable",
            Self::Bmm => "bmm_int_cpu_portable",
            Self::Linear => "linear_int_cpu_portable",
        }
    }

    fn apply(self, inputs: (&Tensor, &Tensor), bias: Option<&Tensor>) -> Tensor {
        let (left, right) = inputs;
        match self {
            Self::Matmul => left.matmul(right),
            Self::Bmm => left.bmm(right),
            Self::Linear => left.linear(right, bias),
        }
        .unwrap()
    }
}

fn schedule(workers: u32) -> &'static str {
    match workers {
        1 => "serial-scalar-cleanup",
        2 => "team2-int-columns",
        4 => "team4-int-columns",
        _ => unreachable!(),
    }
}

fn runtime(product: Product, workers: u32, threading: CpuThreading) -> Option<Runtime> {
    let options = CpuExecutionOptions::new()
        .with_max_workers(4)
        .with_threading(threading);
    let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
    let hardware = executor.hardware();
    let cores = hardware
        .physical_core_count()
        .unwrap_or(hardware.logical_processor_count());

    if workers > 1
        && (!cfg!(feature = "parallel")
            || workers > cores
            || workers as usize > executor.worker_capacity())
    {
        return None;
    }

    Some(
        Runtime::builder()
            .cpu_execution(options)
            .cpu_executor(executor)
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_trace_limit(16)
            .dispatch_mode(DispatchMode::force_schedule(
                (product.kernel(), "1.0.0"),
                (schedule(workers), workers),
            ))
            .build()
            .unwrap(),
    )
}

fn assert_selected(runtime: &Runtime, product: Product, workers: u32) {
    let paths = runtime.selected_paths();
    let products: Vec<_> = paths
        .iter()
        .filter(|path| path.name == product.kernel())
        .collect();
    assert!(!products.is_empty());
    for path in products {
        assert_eq!(path.configuration().name(), schedule(workers));
        assert_eq!(path.workers(), workers);
        assert_eq!(path.isa(), IsaLane::Scalar);
    }
}

fn values<T: IntElement>(count: usize) -> Vec<T> {
    let two = T::ONE.wrapping_add(T::ONE);
    let pattern = [
        !T::ZERO,
        T::MIN,
        two,
        T::ZERO,
        T::ONE,
        (!T::ZERO).wrapping_sub(two),
    ];
    (0..count)
        .map(|index| pattern[index % pattern.len()])
        .collect()
}

fn reference<T: IntElement>(
    inputs: (&[T], &[T], Option<&[T]>),
    shape: (usize, usize, usize, usize),
    product: Product,
) -> Vec<T> {
    let (left, right, bias) = inputs;
    let (batches, rows, inner, columns) = shape;
    let mut output = Vec::with_capacity(batches * rows * columns);
    for batch in 0..batches {
        for row in 0..rows {
            for column in 0..columns {
                let mut sum = T::ZERO;
                for index in 0..inner {
                    let right_index = if product == Product::Linear {
                        column * inner + index
                    } else {
                        (batch * inner + index) * columns + column
                    };
                    sum = sum.wrapping_add(
                        left[(batch * rows + row) * inner + index].wrapping_mul(right[right_index]),
                    );
                }
                if let Some(bias) = bias {
                    sum = sum.wrapping_add(bias[if bias.len() == 1 { 0 } else { column }]);
                }
                output.push(sum);
            }
        }
    }
    output
}

fn boundaries<T: IntElement + Element + Debug>(product: Product) {
    for (batches, rows, inner, columns) in [
        (3, 9, 33, 17),
        (1, 7, 31, 7),
        (1, 8, 32, 8),
        (1, 9, 33, 9),
        (3, 1, 1, 1),
        (3, 9, 0, 25),
        (0, 9, 33, 17),
        (3, 0, 33, 17),
        (3, 9, 33, 0),
    ] {
        let shape = (batches, rows, inner, columns);
        let left = Tensor::from_iter(values::<T>(batches * rows * inner), &[batches, inner, rows])
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let right = if product == Product::Linear {
            Tensor::from_iter(values::<T>(inner * columns), &[inner, columns])
                .unwrap()
                .transpose(0, 1)
                .unwrap()
        } else {
            Tensor::from_iter(
                values::<T>(batches * inner * columns),
                &[batches, columns, inner],
            )
            .unwrap()
            .transpose(1, 2)
            .unwrap()
        };
        let bias = (product == Product::Linear)
            .then(|| Tensor::from_slice(&values::<T>(columns)).unwrap());
        let output = product.apply((&left, &right), bias.as_ref());
        let expected = reference(
            (
                &left.to_vec::<T>().unwrap(),
                &right.to_vec::<T>().unwrap(),
                bias.as_ref()
                    .map(|bias| bias.to_vec::<T>().unwrap())
                    .as_deref(),
            ),
            shape,
            product,
        );
        assert_eq!(output.shape(), &[batches, rows, columns]);
        assert_eq!(
            output.to_vec::<T>().unwrap(),
            expected,
            "{product:?}/{shape:?}"
        );
    }
}

#[test]
fn all_integer_products_match_wrapping_reference_across_teams() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_INTEGER_TEAMS",
        "ops::matmul::tests::int_tests::team::all_integer_products_match_wrapping_reference_across_teams",
    ) {
        return;
    }

    for product in [Product::Matmul, Product::Bmm, Product::Linear] {
        for (workers, threading) in [
            (1, CpuThreading::CallerOnly),
            (1, CpuThreading::HelpersAllowed),
            (2, CpuThreading::HelpersAllowed),
            (4, CpuThreading::HelpersAllowed),
        ] {
            let Some(runtime) = runtime(product, workers, threading) else {
                continue;
            };
            runtime.enter(|| {
                boundaries::<u8>(product);
                boundaries::<i8>(product);
                boundaries::<u16>(product);
                boundaries::<i16>(product);
                boundaries::<u32>(product);
                boundaries::<i32>(product);
                boundaries::<u64>(product);
                boundaries::<i64>(product);
                boundaries::<u128>(product);
                boundaries::<i128>(product);
            });
            assert_selected(&runtime, product, workers);
            if threading == CpuThreading::CallerOnly {
                assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
            }
        }
    }
}

#[test]
fn integer_matmul_teams_preserve_broadcast_offsets_and_projection() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_INTEGER_VIEWS",
        "ops::matmul::tests::int_tests::team::integer_matmul_teams_preserve_broadcast_offsets_and_projection",
    ) {
        return;
    }

    for workers in [1, 2, 4] {
        let Some(runtime) = runtime(Product::Matmul, workers, CpuThreading::HelpersAllowed) else {
            continue;
        };
        runtime.enter(|| {
            let left =
                Tensor::from_iter([1i32, 2, 3, 4], &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();
            let right =
                Tensor::from_iter([5i32, 6, 7, 8, 9, 10], &[1, 1, 1, 1, 1, 1, 1, 1, 3, 2, 1])
                    .unwrap();
            assert_eq!(
                left.matmul(&right).unwrap().to_vec::<i32>().unwrap(),
                [17, 23, 29, 39, 53, 67]
            );

            let storage = Tensor::from_iter(0i32..8, &[8]).unwrap();
            let left = Tensor::from_value(crate::execution::Value::alias_layout(
                storage.value(),
                crate::tensor::Layout::with_offset_strides(&[2, 3], 24, &[-12, -4], 4).unwrap(),
            ));
            let right = Tensor::from_iter(1i32..7, &[3, 2]).unwrap();
            assert_eq!(
                left.matmul(&right).unwrap().to_vec::<i32>().unwrap(),
                [41, 56, 14, 20]
            );

            let vector = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
            assert_eq!(
                vector.matmul(&right).unwrap().to_vec::<i32>().unwrap(),
                [22, 28]
            );
            assert_eq!(
                left.matmul(&vector).unwrap().to_vec::<i32>().unwrap(),
                [28, 10]
            );
            assert_eq!(
                vector.matmul(&vector).unwrap().to_vec::<i32>().unwrap(),
                [14]
            );
        });
        assert_selected(&runtime, Product::Matmul, workers);
    }
}

#[test]
fn integer_linear_teams_preserve_strided_bias_and_vector_weight() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_INTEGER_BIAS",
        "ops::matmul::tests::int_tests::team::integer_linear_teams_preserve_strided_bias_and_vector_weight",
    ) {
        return;
    }

    for workers in [1, 2, 4] {
        let Some(runtime) = runtime(Product::Linear, workers, CpuThreading::HelpersAllowed) else {
            continue;
        };
        runtime.enter(|| {
            let input = Tensor::from_iter(values::<i64>(3 * 9 * 33), &[3, 9, 33]).unwrap();
            let weight = Tensor::from_iter(values::<i64>(17 * 33), &[17, 33]).unwrap();
            let storage = Tensor::from_iter(0i64..35, &[35]).unwrap();
            let bias = Tensor::from_value(crate::execution::Value::alias_layout(
                storage.value(),
                crate::tensor::Layout::with_offset_strides(&[17], 33 * 8, &[-16], 8).unwrap(),
            ));
            for bias in [
                None,
                Some(bias),
                Some(
                    Tensor::from_slice(&[i64::MAX])
                        .unwrap()
                        .reshape(&[])
                        .unwrap(),
                ),
            ] {
                let expected = reference(
                    (
                        &input.to_vec::<i64>().unwrap(),
                        &weight.to_vec::<i64>().unwrap(),
                        bias.as_ref()
                            .map(|bias| bias.to_vec::<i64>().unwrap())
                            .as_deref(),
                    ),
                    (3, 9, 33, 17),
                    Product::Linear,
                );
                assert_eq!(
                    input
                        .linear(&weight, bias.as_ref())
                        .unwrap()
                        .to_vec::<i64>()
                        .unwrap(),
                    expected
                );
            }
            let input = Tensor::from_iter([1i64, 2, 3, 4], &[2, 2]).unwrap();
            let weight = Tensor::from_slice(&[2i64, 3]).unwrap();
            assert_eq!(
                input
                    .linear(&weight, None)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                [8, 18]
            );
            assert_eq!(
                weight
                    .linear(&weight, None)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                [13]
            );
        });
        assert_selected(&runtime, Product::Linear, workers);
    }
}

#[test]
fn automatic_integer_products_stay_serial_and_caller_only_refuses_teams() {
    for product in [Product::Matmul, Product::Bmm, Product::Linear] {
        for threading in [CpuThreading::HelpersAllowed, CpuThreading::CallerOnly] {
            let options = CpuExecutionOptions::new()
                .with_max_workers(4)
                .with_threading(threading);
            let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
            let runtime = Runtime::builder()
                .cpu_execution(options)
                .cpu_executor(executor)
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_trace_limit(4)
                .build()
                .unwrap();
            runtime.enter(|| {
                let left = Tensor::from_iter([2i32; 3 * 9], &[3, 9, 1]).unwrap();
                let right = if product == Product::Linear {
                    Tensor::from_iter([3i32; 25], &[25, 1]).unwrap()
                } else {
                    Tensor::from_iter([3i32; 3 * 25], &[3, 1, 25]).unwrap()
                };
                assert_eq!(
                    product
                        .apply((&left, &right), None)
                        .to_vec::<i32>()
                        .unwrap(),
                    vec![6; 3 * 9 * 25]
                );
            });
            assert_selected(&runtime, product, 1);
            if threading == CpuThreading::CallerOnly {
                assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
            }
        }

        let options = CpuExecutionOptions::new()
            .with_max_workers(4)
            .with_threading(CpuThreading::CallerOnly);
        let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .cpu_executor(executor)
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_mode(DispatchMode::force_schedule(
                (product.kernel(), "1.0.0"),
                (schedule(2), 2),
            ))
            .build()
            .unwrap();
        runtime.enter(|| {
            let input = Tensor::from_iter([2i32], &[1, 1, 1]).unwrap();
            let weight = Tensor::from_iter(
                [3i32],
                if product == Product::Linear {
                    &[1, 1]
                } else {
                    &[1, 1, 1]
                },
            )
            .unwrap();
            let result = match product {
                Product::Matmul => input.matmul(&weight),
                Product::Bmm => input.bmm(&weight),
                Product::Linear => input.linear(&weight, None),
            };
            assert!(result.and_then(|output| output.to_vec::<i32>()).is_err());
        });
        assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
    }
}
