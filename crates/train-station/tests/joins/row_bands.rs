//! Row-band candidate versus the serial path, grant limits and owner-side collection.

use std::sync::atomic::Ordering;

use train_station::TensorIteratorExt;
use train_station::runtime::CpuThreading;

use crate::common::{ErrorKind, Tensor, kind, stack_positions};
use crate::row_probe::{isolate, runtime};

#[test]
fn stack_row_bands_follow_the_actual_grant() {
    if isolate("row_bands::stack_row_bands_follow_the_actual_grant") {
        return;
    }

    let mut schedules = vec![("stack-inner-runs-serial", 1)];
    if cfg!(feature = "parallel") {
        schedules.push(("stack-row-bands-team2", 2));
    }

    for (schedule, workers) in schedules {
        let (runtime, probe) = runtime(Some((schedule, workers)), CpuThreading::HelpersAllowed);
        for shape in [[2048, 256], [2049, 257], [3, 16385], [2, 16384]] {
            runtime.clear_selected_paths();
            probe.runs.store(0, Ordering::Relaxed);

            runtime.enter(|| {
                // Packed offset views with odd row tails and repeated input aliases.
                let base = Tensor::from_iter(
                    (0..(shape[0] + 1) * shape[1]).map(|at| {
                        let bits = [0x8000_0000, 0x7fc1_2345, 0x7f80_0000, 1, 0xff81_2345];
                        f32::from_bits(bits[at % bits.len()])
                    }),
                    &[shape[0] + 1, shape[1]],
                )
                .unwrap();

                let input = base.narrow(0, 1, shape[0]).unwrap();
                let source: Vec<_> = input
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();

                let output = runtime
                    .cpu_executor()
                    .scoped(workers as usize, |grant| {
                        assert_eq!(grant.team_size(), workers as usize);
                        let output = Tensor::stack(&[&input, &input], 1).unwrap();
                        let values = output.to_vec::<f32>().unwrap();
                        // A second observation must reuse the single published result.
                        output.eval().unwrap();
                        values
                    })
                    .unwrap();

                let expected: Vec<_> = source
                    .chunks(shape[1])
                    .flat_map(|row| row.iter().chain(row).copied())
                    .collect();

                assert_eq!(
                    output.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    expected
                );
            });

            let paths = runtime.selected_paths();
            assert_eq!(paths.len(), 1);
            assert_eq!(paths[0].name, "stack_probe");
            assert_eq!(paths[0].configuration().name(), schedule);
            assert_eq!(paths[0].workers(), workers);
            assert_eq!(probe.grant.load(Ordering::Relaxed), workers as usize);
            assert_eq!(probe.runs.load(Ordering::Relaxed), 1);

            if workers > 1 {
                assert!(runtime.cpu_executor().started_worker_count() >= workers as usize - 1);
            }
        }
    }
}

#[test]
fn stack_row_bands_keep_serial_for_small_work_and_denied_helpers() {
    if isolate("row_bands::stack_row_bands_keep_serial_for_small_work_and_denied_helpers") {
        return;
    }

    for threading in [CpuThreading::CallerOnly, CpuThreading::HelpersAllowed] {
        for schedule in [None, Some(("stack-inner-runs-serial", 1))] {
            let (runtime, probe) = runtime(schedule, threading);
            for shape in [[2, 3], [1, 65536], [65536, 1], [2049, 257]] {
                runtime.clear_selected_paths();
                runtime.enter(|| {
                    let input = Tensor::ones(&shape).unwrap();

                    // The outer scope grants only one despite the configured ceiling of eight.
                    runtime
                        .cpu_executor()
                        .scoped(1, |grant| {
                            assert_eq!(grant.team_size(), 1);
                            let output = Tensor::stack(&[&input, &input], 1).unwrap();
                            assert_eq!(
                                output.to_vec::<f32>().unwrap(),
                                vec![1.0; 2 * input.numel()]
                            );
                        })
                        .unwrap();
                });

                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].workers(), 1);
                assert!(
                    !paths[0]
                        .configuration()
                        .name()
                        .starts_with("stack-row-bands-")
                );
                assert_eq!(probe.grant.load(Ordering::Relaxed), 1);
            }

            if threading == CpuThreading::CallerOnly || !cfg!(feature = "parallel") {
                assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
            }
        }
    }
}

#[test]
fn stack_row_bands_refuse_an_unavailable_forced_team_before_publication() {
    if isolate("row_bands::stack_row_bands_refuse_an_unavailable_forced_team_before_publication") {
        return;
    }

    for threading in [CpuThreading::CallerOnly, CpuThreading::HelpersAllowed] {
        let (runtime, probe) = runtime(Some(("stack-row-bands-team2", 2)), threading);

        runtime.enter(|| {
            let input = Tensor::ones(&[2049, 257]).unwrap();
            runtime
                .cpu_executor()
                .scoped(1, |_| {
                    let output = Tensor::stack(&[&input, &input], 1).unwrap();
                    for _ in 0..2 {
                        assert_eq!(kind(output.eval()), ErrorKind::Catalog);
                        assert_eq!(
                            output.to_vec::<f32>().unwrap_err().kind(),
                            ErrorKind::Catalog
                        );
                    }
                })
                .unwrap();

            assert_eq!(input.to_vec::<f32>().unwrap(), vec![1.0; input.numel()]);
            let ragged = Tensor::ones(&[2049, 256]).unwrap();
            assert_eq!(kind(Tensor::stack(&[&input, &ragged], 1)), ErrorKind::Shape);
        });

        assert_eq!(probe.runs.load(Ordering::Relaxed), 0);
        assert!(runtime.selected_paths().is_empty());
    }
}

#[test]
fn stack_row_bands_leave_collection_callbacks_on_the_owner() {
    if isolate("row_bands::stack_row_bands_leave_collection_callbacks_on_the_owner") {
        return;
    }

    let schedule = if cfg!(feature = "parallel") {
        ("stack-row-bands-team2", 2)
    } else {
        ("stack-inner-runs-serial", 1)
    };

    let (runtime, probe) = runtime(Some(schedule), CpuThreading::HelpersAllowed);
    runtime.enter(|| {
        let source =
            Tensor::from_iter((0..2 * 2049 * 257).map(|at| at as f32), &[2, 2049, 257]).unwrap();
        let owner = std::thread::current().id();
        let mut visited = 0;

        let output = source
            .iter_axis(0)
            .unwrap()
            .inspect(|_| {
                assert_eq!(std::thread::current().id(), owner);
                visited += 1;
            })
            .collect_tensor(1)
            .unwrap();

        assert_eq!(visited, 2);
        let values = output.to_vec::<f32>().unwrap();
        let input = source.to_vec::<f32>().unwrap();
        let size = 2049 * 257;

        let expected: Vec<_> = (0..2049)
            .flat_map(|row| {
                input[row * 257..(row + 1) * 257]
                    .iter()
                    .chain(&input[size + row * 257..size + (row + 1) * 257])
                    .copied()
            })
            .collect();
        assert_eq!(values, expected);
    });

    assert_eq!(probe.runs.load(Ordering::Relaxed), 1);
    assert_eq!(probe.grant.load(Ordering::Relaxed), schedule.1 as usize);
    assert_eq!(
        runtime.selected_paths()[0].configuration().name(),
        schedule.0
    );
}

#[test]
fn stack_row_bands_accumulate_duplicate_input_seeded_vjps() {
    if isolate("row_bands::stack_row_bands_accumulate_duplicate_input_seeded_vjps") {
        return;
    }

    let schedule = if cfg!(feature = "parallel") {
        ("stack-row-bands-team2", 2)
    } else {
        ("stack-inner-runs-serial", 1)
    };

    let (runtime, probe) = runtime(Some(schedule), CpuThreading::HelpersAllowed);
    runtime.enter(|| {
        for dim in [1, 2] {
            let leaf = Tensor::ones(&[9, 17, 257])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = Tensor::stack(&[&leaf, &leaf, &leaf], dim).unwrap();
            let weights = Tensor::from_iter(
                (0..output.numel()).map(|position| (position % 31 + 1) as f32),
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

            let (_, positions) = stack_positions(leaf.shape(), 3, dim as usize);
            let mut expected = vec![0.0; leaf.numel()];
            for map in positions {
                for (index, position) in map.into_iter().enumerate() {
                    expected[index] += (position % 31 + 1) as f32;
                }
            }
            assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        }
    });

    assert_eq!(probe.runs.load(Ordering::Relaxed), 2);
    assert_eq!(probe.grant.load(Ordering::Relaxed), schedule.1 as usize);
}
