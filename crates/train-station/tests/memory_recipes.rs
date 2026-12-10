//! R04.07: the three documented memory recipes, run through the public API only.
//!
//! Cold and warm runs, burst, shrink, idle trim, regrowth, exact-limit and one-over
//! reservations, live limit changes, request threads, loader transfers and gradient batches.
//! Every figure is a pool account (`MemoryStats`, plan and pack cache stats), never RSS.
//! First-touch pool counts use four 1 MiB tensors with 8 MiB backing and 4 MiB ready caps.
//! The OS protocol (hardware-validation backlog item A3, first-touch footprint)
//! separates acquisition/touch through teardown; OS phase samples remain outstanding on
//! every target, including WSL2. These assertions establish pool accounting only.
use std::sync::{Arc, Barrier, mpsc};
use std::thread;

use train_station::{
    BuiltinCpuProvider, CompileOptions, CpuExecutionOptions, CpuFeatures, CpuThreading, ErrorKind,
    Fusion, GradientBatch, GradientMerge, GradientWork, MemoryPolicy, Producer, RetentionMode,
    Runtime, RuntimeBuilder, SpecializationPolicy, Tensor, TensorSpec, TuningMode, TuningPolicy,
    no_grad,
};

mod memory_lifecycle;
mod memory_limits;

#[cfg(feature = "io")]
mod checkpoint_inference;

const MIB: usize = 1 << 20;
/// One mebibyte of `f32`.
const ELEMENTS: usize = MIB / 4;

fn build(builder: RuntimeBuilder) -> Runtime {
    builder
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// Evaluated tensors of `mebibytes` each, all live until the vector drops.
fn burst(runtime: &Runtime, count: usize, mebibytes: usize) -> Vec<Tensor> {
    runtime.enter(|| {
        (0..count)
            .map(|_| {
                let tensor = Tensor::full(&[ELEMENTS * mebibytes], 1.0).unwrap();
                tensor.eval().unwrap();
                tensor
            })
            .collect()
    })
}

/// `matmul + add + relu` over square inputs: one plan-cache entry per owner, result `2n + 1`.
fn chain(runtime: &Runtime, edge: usize) -> Vec<f32> {
    runtime.enter(|| {
        let left = Tensor::full(&[edge, edge], 1.0).unwrap();
        let right = Tensor::full(&[edge, edge], 2.0).unwrap();
        let out = left
            .matmul(&right)
            .unwrap()
            .add(&left)
            .unwrap()
            .relu()
            .unwrap();
        out.eval().unwrap();
        out.to_vec::<f32>().unwrap()
    })
}

fn expect_chain(runtime: &Runtime, edge: usize) {
    let expected = (2 * edge + 1) as f32;
    assert!(chain(runtime, edge).iter().all(|value| *value == expected));
}

fn allocation_refused(runtime: &Runtime, mebibytes: usize) {
    let refused = runtime.enter(|| {
        Tensor::full(&[ELEMENTS * mebibytes], 1.0).and_then(|tensor| tensor.eval().map(|_| ()))
    });
    assert_eq!(
        refused.expect_err("over the hard cap").kind(),
        ErrorKind::Allocation
    );
}

#[test]
fn throughput_recipe_retains_within_its_chosen_budget_and_follows_live_limit_changes() {
    let runtime =
        build(Runtime::builder().memory_policy(MemoryPolicy::bounded(8 * MIB, 2 * MIB).unwrap()));

    // A burst larger than the ready budget retains only the budget.
    drop(burst(&runtime, 6, 1));
    let stats = runtime.memory_stats();
    assert_eq!(stats.cached_charge(), 2 * MIB);
    assert_eq!(stats.backing_charge(), 2 * MIB);

    // Warm reuse inside the budget adds no backing.
    drop(burst(&runtime, 2, 1));
    assert_eq!(runtime.memory_stats().backing_charge(), 2 * MIB);

    // Lowering the ready budget to zero drains now and reports no excess.
    assert_eq!(
        runtime.set_memory_policy(MemoryPolicy::bounded(8 * MIB, 0).unwrap()),
        0
    );
    let stats = runtime.memory_stats();
    assert_eq!((stats.backing_charge(), stats.cached_charge()), (0, 0));

    // Lowering the hard cap below live bytes revokes nothing: the excess is reported, new
    // reservations fail, and the cap is honoured again once the owners drop.
    let mut live = burst(&runtime, 6, 1);
    let lowered = MemoryPolicy::bounded(4 * MIB, 4 * MIB)
        .unwrap()
        .with_retention(RetentionMode::Fixed);
    assert_eq!(runtime.set_memory_policy(lowered), 2 * MIB);
    assert_eq!(runtime.memory_stats().backing_charge(), 6 * MIB);
    allocation_refused(&runtime, 1);
    assert!(
        live.iter()
            .all(|tensor| tensor.to_vec::<f32>().unwrap()[0] == 1.0)
    );

    for remaining in (0usize..6).rev() {
        drop(live.pop().unwrap());
        let stats = runtime.memory_stats();
        assert_eq!(stats.backing_charge(), remaining.max(4) * MIB);
        assert_eq!(stats.installed_backing(), remaining.max(4) * MIB);
        assert_eq!(
            stats.cached_charge(),
            4usize.saturating_sub(remaining) * MIB
        );
        assert_eq!(stats.requested_live_bytes(), remaining * MIB);
        assert!(live.iter().all(|tensor| {
            tensor
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .all(|value| value == 1.0)
        }));
    }

    // Raising the cap admits the work again; fixed retention holds the cache cap exactly.
    let fixed = MemoryPolicy::bounded(8 * MIB, 2 * MIB)
        .unwrap()
        .with_retention(RetentionMode::Fixed);
    assert_eq!(runtime.set_memory_policy(fixed), 0);
    drop(burst(&runtime, 6, 1));
    assert_eq!(runtime.memory_stats().cached_charge(), 2 * MIB);
    assert_eq!(runtime.trim_memory(), 2 * MIB);
    drop(burst(&runtime, 6, 1));
    assert_eq!(runtime.memory_stats().cached_charge(), 2 * MIB);
}

#[test]
fn concurrent_owners_share_one_hard_pool_and_multiply_per_owner_plan_caches() {
    let runtime =
        build(Runtime::builder().memory_policy(MemoryPolicy::bounded(6 * MIB, 3 * MIB).unwrap()));
    let phases = Arc::new(Barrier::new(3));
    let mut requests = Vec::new();

    for index in 0..3 {
        let catalog = Arc::clone(runtime.catalog());
        let pool = Arc::clone(runtime.pool());
        let executor = Arc::clone(runtime.cpu_executor());
        let phases = Arc::clone(&phases);
        requests.push(thread::spawn(move || {
            let local = Runtime::from_shared(
                catalog,
                pool,
                CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly),
            )
            .unwrap();

            assert!(Arc::ptr_eq(local.cpu_executor(), &executor));
            let fork = local.fork();
            assert!(!local.same_owner(&fork));
            assert!(local.same_catalog(&fork) && local.same_pool(&fork));
            assert_eq!(local.cpu_client(), fork.cpu_client());

            let live = if index < 2 {
                burst(&local, 3, 1)
            } else {
                Vec::new()
            };

            phases.wait();
            assert_eq!(local.memory_stats().backing_charge(), 6 * MIB);
            if index == 2 {
                allocation_refused(&local, 1);
            }
            phases.wait();
            drop(live);
            phases.wait();

            if index == 0 {
                // Any owner can drain the one shared ready cache.
                local.trim_memory();
                assert_eq!(local.memory_stats().backing_charge(), 0);
            }

            phases.wait();
            for owner in [&local, &fork] {
                expect_chain(owner, 256);
                expect_chain(owner, 256);
                let plans = owner.plan_cache_stats();
                assert_eq!((plans.entries, plans.generations, plans.hits), (1, 1, 1));
            }

            // Keep all registrations and six plan caches alive together.
            phases.wait();
            local.cpu_client()
        }));
    }

    let clients: Vec<_> = requests
        .into_iter()
        .map(|request| request.join().unwrap())
        .collect();

    assert!(clients.iter().all(|client| *client != runtime.cpu_client()));
    assert!(
        clients
            .iter()
            .enumerate()
            .all(|(index, client)| !clients[..index].contains(client))
    );

    assert_eq!(runtime.plan_cache_stats().entries, 0);
    assert!(runtime.memory_stats().backing_charge() <= 6 * MIB);
    runtime.trim_memory();
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
}

#[test]
fn loader_handoff_preserves_address_and_reuses_the_issuing_pool_after_warmup() {
    let trainer = build(Runtime::builder());
    let (batches, incoming) = mpsc::sync_channel(0);
    let (finished, acknowledgements) = mpsc::sync_channel(0);

    let loader = thread::spawn(move || {
        let loader = build(
            Runtime::builder().memory_policy(
                MemoryPolicy::bounded(MIB, MIB)
                    .unwrap()
                    .with_retention(RetentionMode::Fixed),
            ),
        );

        let mut warm_misses = 0;
        for iteration in 0..4 {
            let packet = loader.enter(|| {
                let batch = Tensor::full(&[ELEMENTS], 2.0).unwrap();
                let address = batch.host_read::<f32>().unwrap().as_ref().as_ptr().addr();
                (batch.transfer().unwrap(), address)
            });

            batches.send(packet).unwrap();
            acknowledgements.recv().unwrap();

            assert_eq!(loader.memory_stats().requested_live_bytes(), 0);
            assert_eq!(loader.memory_stats().cached_charge(), MIB);

            let misses = loader.memory_diagnostics().misses;
            if iteration == 0 {
                warm_misses = misses;
                assert_eq!(warm_misses, 1);
            } else {
                assert_eq!(misses - warm_misses, 0, "warm handoff adds no pool misses");
            }
        }
    });

    trainer.enter(|| {
        for _ in 0..4 {
            let (packet, address) = incoming.recv().unwrap();
            {
                let batch = packet.receive().unwrap();
                let read = batch.host_read::<f32>().unwrap();
                assert_eq!(read.as_ref().as_ptr().addr(), address);
                assert!(read.as_ref().iter().all(|value| *value == 2.0));
            }
            drop(packet);
            assert_eq!(trainer.memory_stats().backing_charge(), 0);
            finished.send(()).unwrap();
        }
    });

    loader.join().unwrap();
}

#[test]
fn data_parallel_gradient_batches_merge_on_the_trainer_in_capture_order() {
    let trainer = build(Runtime::builder().memory_policy(MemoryPolicy::bounded(MIB, MIB).unwrap()));
    trainer.enter(|| {
        let weights = Tensor::from_slice(&[2.0f32, -1.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let mut receipts = Vec::new();
        let mut workers = Vec::new();
        for values in [[1.0f32, 2.0], [3.0, 4.0]] {
            let (work, receipt): (GradientWork, _) = Tensor::gradient_work(&[&weights]).unwrap();
            receipts.push(receipt);

            let catalog = Arc::clone(trainer.catalog());
            let pool = Arc::clone(trainer.pool());

            workers.push(thread::spawn(move || {
                let worker = Runtime::from_shared(
                    catalog,
                    pool,
                    CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly),
                )
                .unwrap();
                worker
                    .enter(|| {
                        work.run(|inputs| {
                            let batch = Tensor::from_slice(&values)?;
                            inputs[0].mul(&batch)?.sum()
                        })
                    })
                    .unwrap()
            }));
        }

        let batches: Vec<GradientBatch> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();

        assert!(weights.grad().is_none());
        GradientMerge::backward_all(receipts.into_iter().zip(batches).collect()).unwrap();
        assert_eq!(weights.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 6.0]);
    });
    assert!(trainer.memory_stats().backing_charge() <= MIB);
}

fn source_spec(input: &Tensor) -> TensorSpec {
    TensorSpec::new(
        input.dtype().identity(),
        input.layout().clone(),
        input.device().identity(),
    )
}

#[test]
fn source_fallback_releases_last_use_under_budget() {
    use train_station::{Matmul, Sub};

    let edge = 32;
    let bytes = edge * edge * 4;
    let cap = 3 * bytes;
    for prelaunch in [false, true] {
        let runtime = build(
            Runtime::builder()
                .cpu_features(CpuFeatures::none())
                .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
                .packed_cache_limits(0, 0)
                .dispatch_trace_limit(64)
                .tuning(TuningPolicy::DEFAULT.with_mode(TuningMode::Disabled)),
        );
        runtime.enter(|| {
            let _guard = no_grad();
            let input = Tensor::ones(&[edge, edge]).unwrap();
            input.eval().unwrap();

            let mut builder = Fusion::builder(&runtime);
            let input_slot = builder.input(source_spec(&input)).unwrap();
            let mut result = builder
                .operation_single(Matmul::new(false, false), &[input_slot, input_slot])
                .unwrap();

            for _ in 0..8 {
                result = builder
                    .operation_single(Sub, &[result, input_slot])
                    .unwrap();
            }

            let source = builder.finish(&[result]).unwrap();

            runtime.clear_selected_paths();
            let outputs = if prelaunch {
                let artifact = runtime
                    .compile(
                        &source,
                        CompileOptions::new().policy(SpecializationPolicy::Required),
                    )
                    .unwrap();
                assert_eq!(
                    artifact.report().unwrap().variants()[0].producer(),
                    Producer::PhysicalLayout
                );
                // Two private scratch buffers plus the escaping result cannot
                // coexist with the input under this cap. Only source replay fits.
                artifact.apply(&[&input]).unwrap()
            } else {
                source.apply_unfused(&runtime, &[&input]).unwrap()
            };

            assert_eq!(outputs[0].to_vec::<f32>().unwrap(), vec![24.0; edge * edge]);

            let paths = runtime.selected_paths();
            assert_eq!(
                paths
                    .iter()
                    .filter(|path| path.name.starts_with("matmul"))
                    .count(),
                1
            );
            assert_eq!(
                paths
                    .iter()
                    .filter(|path| path.name.starts_with("sub"))
                    .count(),
                8
            );

            assert_eq!(runtime.memory_diagnostics().peak_charged, cap);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 2 * bytes);

            drop(outputs);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), bytes);
        });
    }
}

#[test]
fn source_fallback_releases_last_use_under_budget_preserves_fanout_and_projections() {
    use train_station::Add;

    let bytes = 4096;
    let runtime = build(
        Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(4 * bytes, 0).unwrap())
            .dispatch_trace_limit(32),
    );
    runtime.enter(|| {
        let _guard = no_grad();
        let input = Tensor::ones(&[bytes / 4]).unwrap();
        input.eval().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let left = builder.input(source_spec(&input)).unwrap();
        let right = builder.input(source_spec(&input)).unwrap();
        let first = builder.operation_single(Add, &[left, left]).unwrap();
        let branch = builder.operation_single(Add, &[first, right]).unwrap();
        let last = builder.operation_single(Add, &[first, branch]).unwrap();
        builder.operation_single(Add, &[last, left]).unwrap();
        let source = builder.finish(&[first, first, last]).unwrap();

        runtime.clear_selected_paths();
        let outputs = source.apply_unfused(&runtime, &[&input, &input]).unwrap();

        for (output, expected) in outputs.iter().zip([2.0, 2.0, 5.0]) {
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![expected; bytes / 4]);
        }

        assert_eq!(
            runtime.selected_paths().len(),
            4,
            "each source node runs once"
        );
        assert_eq!(runtime.memory_diagnostics().peak_charged, 4 * bytes);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 3 * bytes);

        drop(outputs);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), bytes);
    });
}

#[test]
fn source_fallback_releases_last_use_under_budget_observes_unreturned_first_error() {
    use train_station::{DivFloor, Remainder};

    let runtime = build(Runtime::builder().dispatch_trace_limit(16));
    runtime.enter(|| {
        let _guard = no_grad();
        let input = Tensor::from_slice(&[4i64, 8]).unwrap();
        let zero = Tensor::from_slice(&[0i64, 0]).unwrap();
        input.eval().unwrap();
        zero.eval().unwrap();

        let expected = input
            .div_floor(&zero)
            .unwrap()
            .eval()
            .expect_err("integer zero divisor");

        let mut builder = Fusion::builder(&runtime);
        let value = builder.input(source_spec(&input)).unwrap();
        let divisor = builder.input(source_spec(&zero)).unwrap();
        builder
            .operation_single(DivFloor, &[value, divisor])
            .unwrap();
        builder
            .operation_single(Remainder, &[value, divisor])
            .unwrap();
        let source = builder.finish(&[value]).unwrap();

        let live = runtime.memory_stats().requested_live_bytes();
        runtime.clear_selected_paths();
        let error = source
            .apply_unfused(&runtime, &[&input, &zero])
            .map(|_| ())
            .expect_err("the unreturned first node still fails");

        assert_eq!(error.kind(), expected.kind());
        assert_eq!(error.message(), expected.message());

        let paths = runtime.selected_paths();
        assert_eq!(paths.len(), 1, "the second failing source node never runs");
        assert!(paths[0].name.starts_with("div_floor"));
        assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
    });
}

#[test]
fn source_fallback_releases_last_use_under_budget_keeps_autograd_saves() {
    use train_station::Square;

    let runtime = build(Runtime::builder());
    runtime.enter(|| {
        let input = Tensor::from_slice(&[2.0f32])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let mut builder = Fusion::builder(&runtime);
        let value = builder.input(source_spec(&input)).unwrap();
        let squared = builder.operation_single(Square, &[value]).unwrap();
        let fourth = builder.operation_single(Square, &[squared]).unwrap();
        let source = builder.finish(&[fourth]).unwrap();

        let outputs = source.apply_unfused(&runtime, &[&input]).unwrap();
        assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [16.0]);
        outputs[0]
            .backward_with(
                train_station::BackwardOptions::new()
                    .with_seed(Tensor::ones(&[1]).unwrap())
                    .with_retain(false),
            )
            .unwrap();

        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [32.0]);
    });
}
