//! I17: first-order item contributions share their invocation-local destination.
//!
//! Arithmetic: K scalar picks of an M-cell parent now need one M-cell zero fill and
//! K seeded writes, rather than K parent-shaped fills plus dense merges. The pool
//! probes count checkouts (hits + misses), including warm reuse, rather than RSS or
//! elapsed time. `Scatter::zeroed` performs one zero fill per checkout on this path.
//!
//! B1/B3 panel handoff: freeze the first test's 512 x 512 F32 parent, K = 1, 8, 64
//! scalar picks and nonleading-axis slabs, caller-only CPU execution and nonunit seeds.
//! Time completed functional requests through result observation and drop, retaining
//! the primal graph across repetitions. Compare the immediate dense functional
//! incumbent, ordinary backward and matched LibTorch/Python autograd.grad indexing.
//! Keep tiny/empty, mixed dense/item, escaped-item and create_graph controls separate;
//! higher-order requests still use differentiable dense adjoints. Timing and any
//! further default-selection decisions belong to B1–B5.
//! The B1 matrix's reserved iteration-sparse-backward recipe uses implicit slots;
//! the matrix also reserves functional-item-vjp with these fixtures and autograd.grad.
//! The integration incumbent is f9e97039; B1 also retains its task-initial baseline.

use std::sync::Arc;

use crate::dtype::F32Storage;
use crate::gradtrack::backhaul::start::run_many;
use crate::ops::IndexSpec;
use crate::{
    BackwardOptions, Bf16, BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, CpuThreading,
    ErrorKind, F16, GradientOptions, Runtime, Tensor,
};

fn runtime() -> Runtime {
    let options = CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(CpuThreading::CallerOnly);
    Runtime::builder()
        .cpu_executor(Arc::new(CpuExecutor::try_new(options.clone()).unwrap()))
        .cpu_execution(options)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn bits<E: F32Storage>(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<E>()
        .unwrap()
        .into_iter()
        .map(|value| value.expand().to_bits())
        .collect()
}

fn request(outputs: &[&Tensor], inputs: &[&Tensor], seeds: &[Tensor]) -> Vec<Option<Tensor>> {
    Tensor::gradients(
        outputs,
        inputs,
        GradientOptions {
            seeds: Some(seeds.to_vec()),
            create_graph: false,
        },
    )
    .unwrap()
}

#[test]
fn functional_item_vjp_uses_one_parent_accumulator() {
    let runtime = runtime();
    runtime.enter(|| {
        let parent = Tensor::zeros(&[512, 512])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        for slabs in [false, true] {
            for count in [1, 8, 64] {
                let outputs: Vec<_> = (0..count)
                    .map(|index| {
                        if slabs {
                            parent.iter_axis(1).unwrap().nth(index * 7).unwrap()
                        } else {
                            parent.iter().nth(index * 4093).unwrap()
                        }
                    })
                    .collect();

                let seeds: Vec<_> = outputs
                    .iter()
                    .enumerate()
                    .map(|(index, output)| {
                        Tensor::from_iter(
                            std::iter::repeat_n(index as f32 + 2.0, output.numel()),
                            output.shape(),
                        )
                        .unwrap()
                    })
                    .collect();

                let outputs: Vec<_> = outputs.iter().collect();
                for _ in 0..2 {
                    let before = runtime.memory_diagnostics();
                    let live_before = runtime.memory_stats().requested_live_bytes();
                    let result = request(&outputs, &[&parent], &seeds);
                    let after = runtime.memory_diagnostics();

                    assert_eq!(
                        after.hits + after.misses - before.hits - before.misses,
                        1,
                        "one parent checkout and zero fill for K={count}, slabs={slabs}"
                    );
                    assert_eq!(
                        runtime.memory_stats().requested_live_bytes() - live_before,
                        parent.numel() * size_of::<f32>()
                    );

                    let gradient = result[0].as_ref().unwrap();
                    assert_eq!(gradient.shape(), parent.shape());
                    assert_eq!(gradient.dtype(), parent.dtype());
                    assert_eq!(gradient.device(), parent.device());

                    let mut expected = vec![0.0f32; parent.numel()];
                    for index in 0..count {
                        if slabs {
                            for row in 0..512 {
                                expected[row * 512 + index * 7] = index as f32 + 2.0;
                            }
                        } else {
                            expected[index * 4093] = index as f32 + 2.0;
                        }
                    }

                    assert_eq!(gradient.to_vec::<f32>().unwrap(), expected);
                    assert!(parent.grad().is_none());
                }
            }
        }
    });
}

fn observable_items<E: F32Storage>() {
    let runtime = runtime();
    runtime.enter(|| {
        let leaf = Tensor::from_iter(std::iter::repeat_n(E::compress(1.0), 24), &[24])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let parent = leaf.reshape(&[2, 3, 4]).unwrap();
        parent.retain_grad().unwrap();
        let item = parent.iter_axis(1).unwrap().nth(1).unwrap();
        item.retain_grad().unwrap();
        let output = item.add(&item).unwrap();
        let other = parent.iter().nth(23).unwrap();
        let unused = parent.iter().next().unwrap();

        let seed = Tensor::from_iter(
            [2.0, -3.0, -0.0, 5.0, 7.0, -11.0, 13.0, -17.0].map(E::compress),
            item.shape(),
        )
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .contiguous()
        .unwrap()
        .transpose(0, 1)
        .unwrap();

        assert!(!seed.layout().is_contiguous());
        let seeds = [seed, Tensor::scalar(E::compress(-0.0)).unwrap()];

        let explicit = [
            parent.select(1, 1).unwrap(),
            parent
                .index(&[
                    IndexSpec::Index(1),
                    IndexSpec::Index(2),
                    IndexSpec::Index(3),
                ])
                .unwrap(),
        ];

        let explicit_output = explicit[0].add(&explicit[0]).unwrap();
        let item_expected = seeds[0].add(&seeds[0]).unwrap();
        let baseline = request(&[&explicit_output, &explicit[1]], &[&parent, &leaf], &seeds);
        let expected = bits::<E>(baseline[0].as_ref().unwrap());

        for _ in 0..2 {
            let results = request(
                &[&output, &other],
                &[&unused, &parent, &item, &leaf, &parent],
                &seeds,
            );

            assert!(results[0].is_none());
            assert_eq!(
                bits::<E>(results[2].as_ref().unwrap()),
                bits::<E>(&item_expected)
            );

            for ordinal in [1, 3, 4] {
                let result = results[ordinal].as_ref().unwrap();
                assert_eq!(bits::<E>(result), expected);
                assert_eq!(result.dtype(), parent.dtype());
                assert_eq!(result.device(), parent.device());
                assert!(result.track().is_none());
            }

            assert_eq!(results[1].as_ref().unwrap().shape(), parent.shape());
            assert_eq!(results[3].as_ref().unwrap().shape(), leaf.shape());
            assert!(leaf.grad().is_none() && parent.grad().is_none() && item.grad().is_none());
        }

        run_many(
            &runtime,
            vec![(output, seeds[0].clone()), (other, seeds[1].clone())],
        )
        .unwrap();

        assert_eq!(bits::<E>(&leaf.grad().unwrap()), expected);
        assert_eq!(bits::<E>(&parent.grad().unwrap()), expected);
        assert_eq!(bits::<E>(&item.grad().unwrap()), bits::<E>(&item_expected));
    });
}

#[test]
fn functional_item_vjp_preserves_requested_items_duplicates_and_unused_inputs() {
    observable_items::<f32>();
    observable_items::<F16>();
    observable_items::<Bf16>();
}

#[test]
fn functional_item_vjp_preserves_dense_add_order_and_zero_signs() {
    let runtime = runtime();
    runtime.enter(|| {
        for (positions, weights) in [
            (vec![2], vec![-0.0f32]),
            (vec![2, 2], vec![-0.0, -0.0]),
            (vec![2, 3], vec![-0.0, -0.0]),
            (vec![2, 2, 2], vec![1.0e20, -1.0e20, 1.0]),
        ] {
            let parent = Tensor::ones(&[6]).unwrap().requires_grad(true).unwrap();

            let items: Vec<_> = positions
                .iter()
                .map(|&index| parent.iter().nth(index).unwrap())
                .collect();

            let explicit: Vec<_> = positions
                .iter()
                .map(|&index| parent.select(0, index as i64).unwrap())
                .collect();

            let seeds: Vec<_> = weights
                .iter()
                .map(|&weight| Tensor::scalar(weight).unwrap())
                .collect();

            let expected = request(&explicit.iter().collect::<Vec<_>>(), &[&parent], &seeds);
            let result = request(&items.iter().collect::<Vec<_>>(), &[&parent], &seeds);

            assert_eq!(
                bits::<f32>(result[0].as_ref().unwrap()),
                bits::<f32>(expected[0].as_ref().unwrap())
            );

            run_many(&runtime, items.into_iter().zip(seeds).collect()).unwrap();

            assert_eq!(
                bits::<f32>(&parent.grad().unwrap()),
                bits::<f32>(result[0].as_ref().unwrap())
            );

            if positions.len() == 3 {
                assert_eq!(result[0].as_ref().unwrap().to_vec::<f32>().unwrap()[2], 1.0);
            }
        }
    });
}

#[test]
fn functional_item_vjp_merges_dense_and_sparse_contributions_in_arrival_order() {
    let runtime = runtime();
    runtime.enter(|| {
        for dense_first in [false, true] {
            let parent = Tensor::ones(&[6]).unwrap().requires_grad(true).unwrap();
            let item = parent.iter().nth(2).unwrap();
            let explicit = parent.select(0, 2).unwrap();
            let dense = parent.mul(&Tensor::scalar(1.0f32).unwrap()).unwrap();
            let dense_seed = Tensor::from_slice(&[-0.0f32, 2.0, -0.0, 4.0, -0.0, 6.0]).unwrap();
            let item_seed = Tensor::scalar(-0.0f32).unwrap();

            let (outputs, controls, seeds) = if dense_first {
                (
                    [&dense, &item],
                    [&dense, &explicit],
                    [dense_seed, item_seed],
                )
            } else {
                (
                    [&item, &dense],
                    [&explicit, &dense],
                    [item_seed, dense_seed],
                )
            };

            let expected = request(&controls, &[&parent], &seeds);
            let result = request(&outputs, &[&parent], &seeds);

            assert_eq!(
                bits::<f32>(result[0].as_ref().unwrap()),
                bits::<f32>(expected[0].as_ref().unwrap())
            );

            run_many(&runtime, outputs.into_iter().cloned().zip(seeds).collect()).unwrap();

            assert_eq!(
                bits::<f32>(&parent.grad().unwrap()),
                bits::<f32>(result[0].as_ref().unwrap())
            );
        }
    });
}

#[test]
fn functional_item_vjp_keeps_the_higher_order_inverse_edge() {
    let parent = Tensor::ones(&[6]).unwrap().requires_grad(true).unwrap();
    let item = parent.iter().nth(2).unwrap();
    let seed = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();

    let first = Tensor::gradients(
        &[&item],
        &[&parent],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: true,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();

    assert!(first.track().is_some());
    assert_eq!(
        first.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    );

    let second_seed = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let second = request(&[&first], &[&seed], &[second_seed]);
    assert_eq!(second[0].as_ref().unwrap().to_vec::<f32>().unwrap(), [3.0]);
    assert!(parent.grad().is_none() && seed.grad().is_none());
}

#[test]
fn functional_item_vjp_rejects_bad_seeds_without_changing_slots_or_history() {
    let parent = Tensor::ones(&[6]).unwrap().requires_grad(true).unwrap();
    let item = parent.iter().nth(2).unwrap();
    item.retain_grad().unwrap();

    item.backward_with(BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();

    let before = bits::<f32>(&parent.grad().unwrap());
    let retained_before = bits::<f32>(&item.grad().unwrap());

    let error = Tensor::gradients(
        &[&item],
        &[&parent],
        GradientOptions {
            seeds: Some(vec![Tensor::scalar(3.0f64).unwrap()]),
            create_graph: false,
        },
    )
    .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Dtype);
    let result = request(&[&item], &[&parent], &[Tensor::scalar(3.0f32).unwrap()]);
    assert_eq!(result[0].as_ref().unwrap().to_vec::<f32>().unwrap()[2], 3.0);
    assert_eq!(bits::<f32>(&parent.grad().unwrap()), before);
    assert_eq!(bits::<f32>(&item.grad().unwrap()), retained_before);
}
