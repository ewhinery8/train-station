//! Serial Stack candidate controls; timing and promotion belong to B1/B3.

use train_station::{BuiltinCpuProvider, CpuExecutionOptions, Runtime, TensorIteratorExt};

use crate::common::*;

#[test]
fn stack_inner_runs_preserve_native_encodings_and_view_order() {
    for inner_runs in [false, true] {
        stack_runtime(inner_runs).enter(|| {
            let bits = [0x8000_0000, 0x7fc1_2345, 0x7f80_0000, 1, 0xff81_2345];
            let base = Tensor::from_iter(
                bits.into_iter().cycle().take(20).map(f32::from_bits),
                &[4, 5],
            )
            .unwrap();
            let views = [
                base.narrow(0, 1, 2).unwrap(),
                base.narrow(1, 1, 3).unwrap(),
                base.transpose(0, 1).unwrap(),
                base.select(0, 1).unwrap().expand(&[3, 5]).unwrap(),
            ];

            for input in views {
                let source: Vec<_> = input
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                for dim in 0..=input.rank() {
                    let output = Tensor::stack(&[&input, &input], dim as isize).unwrap();
                    let (_, positions) = stack_positions(input.shape(), 2, dim);
                    let mut expected = vec![0; output.numel()];

                    for map in positions {
                        for (&position, &bits) in map.iter().zip(&source) {
                            expected[position] = bits;
                        }
                    }

                    let actual: Vec<_> = output
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();

                    assert_eq!(actual, expected);
                }
            }
        });
    }
}

#[test]
fn stack_inner_runs_keep_promoted_inputs_on_general_placement() {
    for inner_runs in [false, true] {
        stack_runtime(inner_runs).enter(|| {
            let integer = Tensor::from_iter([1i64, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
            let float =
                Tensor::from_iter([10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3]).unwrap();

            let output = Tensor::stack(&[&integer, &float], 1).unwrap();
            assert_eq!(output.shape(), &[2, 2, 3]);
            assert_eq!(
                output.to_vec::<f32>().unwrap(),
                [
                    1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 4.0, 5.0, 6.0, 40.0, 50.0, 60.0
                ]
            );
        });
    }
}

#[test]
fn stack_inner_runs_accumulate_duplicate_input_seeded_vjps() {
    for inner_runs in [false, true] {
        stack_runtime(inner_runs).enter(|| {
            for dim in 0..=2 {
                let leaf = Tensor::ones(&[2, 3]).unwrap().requires_grad(true).unwrap();
                let output = Tensor::stack(&[&leaf, &leaf, &leaf], dim as isize).unwrap();
                let weights = Tensor::from_iter(
                    (1..=output.numel()).map(|value| value as f32),
                    output.shape(),
                )
                .unwrap();
                output
                    .mul(&weights)
                    .unwrap()
                    .sum()
                    .unwrap()
                    .backward()
                    .unwrap();

                let (_, positions) = stack_positions(leaf.shape(), 3, dim);
                let mut expected = vec![0.0; leaf.numel()];
                for map in positions {
                    for (at, position) in map.into_iter().enumerate() {
                        expected[at] += (position + 1) as f32;
                    }
                }
                assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), expected);
            }
        });
    }
}

#[test]
fn stack_inner_runs_match_serial_stack_and_transformed_collection() {
    for shape in [[2, 3, 5], [2, 2048, 256]] {
        let mut incumbent = None;
        for inner_runs in [false, true] {
            let runtime = stack_runtime(inner_runs);
            let actual = runtime.enter(|| {
                let base = Tensor::from_iter(
                    (0..shape.iter().product()).map(|at: usize| (at % 17) as f32),
                    &shape,
                )
                .unwrap();
                let pieces: Vec<_> = base
                    .iter_axis(0)
                    .unwrap()
                    .map(|item| item.square().unwrap())
                    .collect();
                let refs: Vec<_> = pieces.iter().collect();
                let direct = Tensor::stack(&refs, 1).unwrap().to_vec::<f32>().unwrap();
                let collected = base
                    .iter_axis(0)
                    .unwrap()
                    .map(|item| item.square())
                    .collect_tensor(1)
                    .unwrap();

                assert_eq!(collected.to_vec::<f32>().unwrap(), direct);
                direct
            });

            let path = runtime
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "stack_cpu")
                .expect("Stack ran");

            assert_eq!(path.workers(), 1);
            assert_eq!(
                path.configuration().name(),
                if inner_runs {
                    "stack-inner-runs-serial"
                } else {
                    "opaque-serial"
                }
            );

            if let Some(expected) = &incumbent {
                assert_eq!(&actual, expected);
            } else {
                incumbent = Some(actual);
            }
        }
    }
}

#[test]
fn stack_inner_runs_remain_unselected_without_forcing() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::ones(&[3, 5]).unwrap();
        Tensor::stack(&[&input, &input], 1).unwrap().eval().unwrap();
    });

    let paths = runtime.selected_paths();
    assert!(paths.iter().any(|path| path.name == "stack_cpu"));
    assert!(
        paths
            .iter()
            .all(|path| path.configuration().name() != "stack-inner-runs-serial")
    );
}
