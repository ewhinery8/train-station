//! Invocation ownership, public boundaries and source-order counterexamples.
use crate::ops::{Add, Matmul, Square};
use crate::plan::{
    Fusion,
    compile::tests::{spec, traced_runtime},
    layout::tests::pair,
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use crate::{BuiltinCpuProvider, Runtime, Tensor};
#[test]
fn physical_artifact_is_data_free_and_retires_all_private_leases() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let artifact = {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
            let weak = std::rc::Rc::downgrade(left.value());
            let fusion = pair(&runtime, (&left, &right), false);
            let binding =
                crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
            let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
                .unwrap()
                .unwrap()
                .into_executable(&runtime)
                .unwrap();

            let schedule = artifact.plan().physical.as_ref().unwrap();
            let representation = schedule.representations[1].as_ref().unwrap();
            assert_eq!((representation.first, representation.last), (0, 1));
            assert_eq!(representation.bytes, 65 * 320);
            assert_eq!(representation.spec.layout.numel(), 65 * 65);

            drop(left);
            drop(right);
            drop(fusion);
            drop(binding);
            assert!(weak.upgrade().is_none());
            artifact
        };

        let before = runtime.memory_stats();

        for factor in [2.0f32, -3.0] {
            let left = Tensor::from_iter(std::iter::repeat_n(factor, 65 * 65), &[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
            right.eval().unwrap();

            runtime.clear_selected_paths();
            let output = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);

            assert_eq!(
                output.to_vec::<f32>().unwrap(),
                vec![130.0 * factor; 65 * 65]
            );
            assert_eq!(
                runtime
                    .selected_paths()
                    .iter()
                    .filter(|path| path.name == "physical_pack")
                    .count(),
                1
            );

            let view = output.transpose(0, 1).unwrap();
            assert_eq!(view.to_vec::<f32>().unwrap(), vec![130.0 * factor; 65 * 65]);
        }

        runtime.clear_packed_cache();
        runtime.trim_memory();

        assert_eq!(
            runtime.memory_stats().requested_live_bytes(),
            before.requested_live_bytes()
        );
    });
}

#[test]
fn physical_escaping_producer_and_duplicate_edges_keep_public_layout() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let input = Tensor::from_iter((0..65 * 65).map(|i| (i % 7) as f32 * 0.25 - 0.5), &[65, 65])
            .unwrap()
            .transpose(0, 1)
            .unwrap();

        let mut builder = Fusion::builder(&runtime);
        let input_slot = builder.input(spec(&input)).unwrap();
        let first = builder
            .operation(Matmul::new(false, false), &[input_slot, input_slot])
            .unwrap()[0];
        let second = builder
            .operation(Matmul::new(false, false), &[input_slot, input_slot])
            .unwrap()[0];
        let output = builder.operation(Add, &[first, second]).unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let expected = fusion
            .apply_unfused(&runtime, &[&input])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();

        runtime.clear_selected_paths();
        let actual = fusion
            .apply(&runtime, &[&input])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(
            runtime
                .selected_paths()
                .iter()
                .filter(|path| path.name == "physical_pack")
                .count(),
            1
        );

        let mut builder = Fusion::builder(&runtime);
        let slot = builder.input(spec(&input)).unwrap();
        let squared = builder.operation(Square, &[slot]).unwrap()[0];
        let first = builder
            .operation(Matmul::new(false, false), &[slot, squared])
            .unwrap()[0];
        let second = builder
            .operation(Matmul::new(false, false), &[squared, slot])
            .unwrap()[0];
        let output = builder.operation(Add, &[first, second]).unwrap()[0];
        let fusion = builder.finish(&[squared, output]).unwrap();
        let expected = fusion.apply_unfused(&runtime, &[&input]).unwrap();

        runtime.clear_selected_paths();
        let actual = fusion.apply(&runtime, &[&input]).unwrap();

        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.layout(), expected.layout());
            assert_eq!(
                actual.to_vec::<f32>().unwrap(),
                expected.to_vec::<f32>().unwrap()
            );
        }

        assert!(
            !runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "physical_producer")
        );
    });
}

#[test]
fn physical_borrowed_producer_survives_every_compatible_reader() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        // K terms sit two elements apart. Readers pack such a left operand on every ISA, so
        // the right operand they share is worth a prepared layout.
        let left_base = Tensor::from_iter(
            (0..65 * 130).map(|i| (i % 7) as f32 * 0.125 - 0.375),
            &[65, 130],
        )
        .unwrap();
        let layout =
            crate::tensor::Layout::with_offset_strides(&[65, 65], 0, &[520, 8], 4).unwrap();
        let left = Tensor::from_value(crate::execution::Value::alias_layout(
            left_base.value(),
            layout,
        ));
        let right = Tensor::from_iter(
            (0..65 * 64).map(|i| (i % 5) as f32 * 0.125 - 0.25),
            &[65, 64],
        )
        .unwrap();

        let mut builder = Fusion::builder(&runtime);
        let x = builder.input(spec(&left)).unwrap();
        let y = builder.input(spec(&right)).unwrap();
        let producer = builder
            .operation(Matmul::new(false, false), &[x, y])
            .unwrap()[0];
        let first = builder
            .operation(Matmul::new(false, false), &[x, producer])
            .unwrap()[0];
        let second = builder
            .operation(Matmul::new(false, false), &[x, producer])
            .unwrap()[0];
        let output = builder.operation(Add, &[first, second]).unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let plan = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap();

        let schedule = plan.physical.as_ref().unwrap();
        let representation = schedule.representations[producer.index()].as_ref().unwrap();
        assert_eq!(
            representation.preparation,
            super::super::Preparation::Direct
        );
        assert_eq!(representation.bytes, 0);
        assert_eq!(schedule.last[producer.index()], 2);

        let expected = fusion
            .apply_unfused(&runtime, &[&left, &right])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();

        let artifact = plan.into_executable(&runtime).unwrap();
        let actual = artifact
            .run(&runtime, &[&left, &right])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn physical_stale_grant_replays_source_and_allocation_failure_releases_buffers() {
    let options = CpuExecutionOptions::new().with_max_workers(4);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::try_new(options.clone()).unwrap());
    let runtime = Runtime::builder()
        .cpu_execution(options)
        .cpu_executor(std::sync::Arc::clone(&executor))
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let left = Tensor::ones(&[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap();
        left.eval().unwrap();
        right.eval().unwrap();

        let fusion = pair(&runtime, (&left, &right), true);
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        executor.set_capacity(1).unwrap();
        assert_eq!(
            artifact.run(&runtime, &[&left, &right]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            vec![130.0; 65 * 65]
        );
        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.workers() == 1)
        );
        #[cfg(feature = "parallel")]
        assert_eq!(artifact.plan().worker_limit(), 4);
        #[cfg(not(feature = "parallel"))]
        assert_eq!(artifact.plan().worker_limit(), 1);
    });

    let runtime = Runtime::builder()
        .memory_policy(crate::memory::MemoryPolicy::bounded(4096, 0).unwrap())
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let left = Tensor::ones(&[7, 19]).unwrap();
        let right = Tensor::ones(&[17, 19]).unwrap().transpose(0, 1).unwrap();
        left.eval().unwrap();
        right.eval().unwrap();

        let fusion = pair(&runtime, (&left, &right), false);
        let before = runtime.memory_stats().requested_live_bytes();

        assert_eq!(
            fusion
                .apply(&runtime, &[&left, &right])
                .expect_err("allocation must fail")
                .kind(),
            crate::ErrorKind::Allocation
        );
        assert_eq!(runtime.memory_stats().requested_live_bytes(), before);
        assert_eq!(left.to_vec::<f32>().unwrap(), vec![1.0; 7 * 19]);
    });
}

/// A pending F32 external whose evaluation fails: an out-of-range gather index is an `Index`
/// error at realization (`log(-1)` served here until `log` became total).
fn failing_external() -> Tensor {
    Tensor::from_slice(&[1.0f32])
        .unwrap()
        .gather(0, &Tensor::from_slice(&[7i64]).unwrap())
        .unwrap()
}

#[test]
fn physical_pending_external_guard_preserves_unobserved_errors_and_source_order() {
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let left = Tensor::ones(&[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap();
        let unused = failing_external();

        let mut builder = Fusion::builder(&runtime);
        let x = builder.input(spec(&left)).unwrap();
        let y = builder.input(spec(&right)).unwrap();
        builder.input(spec(&unused)).unwrap();
        let output = builder
            .operation(Matmul::new(false, false), &[x, y])
            .unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let binding = crate::plan::region::bind_nodes(
            &fusion,
            vec![spec(&left), spec(&right), spec(&unused)],
        )
        .unwrap();

        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        assert_eq!(
            artifact.run(&runtime, &[&left, &right, &unused]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            vec![65.0; 65 * 65]
        );
        assert!(unused.to_vec::<f32>().is_err());

        let left = left.requires_grad(true).unwrap();
        let unused = failing_external();

        let mut builder = Fusion::builder(&runtime);
        let x = builder.input(spec(&left)).unwrap();
        let y = builder.input(spec(&right)).unwrap();
        let z = builder.input(spec(&unused)).unwrap();
        builder.operation(Square, &[z]).unwrap();
        let output = builder
            .operation(Matmul::new(false, false), &[x, y])
            .unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let binding = crate::plan::region::bind_nodes(
            &fusion,
            vec![spec(&left), spec(&right), spec(&unused)],
        )
        .unwrap();

        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        assert!(artifact.run(&runtime, &[&left, &right, &unused]).is_err());
    });
}

#[test]
fn scratch_matches_same_fused_whole_buffers_with_fewer_checkouts() {
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let left = Tensor::ones(&[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
        right.eval().unwrap();
        let fusion = pair(&runtime, (&left, &right), true);

        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let plan = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap();

        assert_eq!(plan.scratch.len(), 1);
        let artifact = plan.into_executable(&runtime).unwrap();

        let checkouts = || {
            let stats = runtime.pool().diagnostics();
            stats.hits + stats.misses
        };

        let before = checkouts();
        let expected = crate::plan::scratch::tests::whole(|| {
            artifact
                .run(&runtime, &[&left, &right])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap()
        });

        let whole = checkouts() - before;
        let before = checkouts();
        let output = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
        let scratch = checkouts() - before;

        assert_eq!(output.to_vec::<f32>().unwrap(), expected);
        assert!(scratch < whole, "scratch={scratch}, whole={whole}");

        let escaped = output.host_read::<f32>().unwrap();

        for _ in 0..3 {
            let replay = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
            assert_eq!(replay.to_vec::<f32>().unwrap(), expected);
        }

        assert_eq!(escaped.as_ref(), expected);
    });
}

#[test]
fn physical_producer_chain_yields_to_gradient_demand_and_keeps_untracked_path() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    use crate::BackwardOptions;

    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let (rows, inner, cols) = (131usize, 65usize, 33usize);

        let left_values: Vec<f32> = (0..rows * inner)
            .map(|index| (index % 5) as f32 * 0.125 - 0.25)
            .collect();
        let right_values: Vec<f32> = (0..inner * cols)
            .map(|index| (index % 7) as f32 * 0.25 - 0.5)
            .collect();

        let make = |tracked: bool| {
            // K terms sit two elements apart. Readers pack such a left operand on every
            // ISA, so the right operand they share is worth a prepared layout.
            let spread = left_values.iter().flat_map(|&value| [value, 0.0]);
            let base = Tensor::from_iter(spread, &[rows, 2 * inner]).unwrap();
            let strides = [(8 * inner) as isize, 8];
            let layout =
                crate::tensor::Layout::with_offset_strides(&[rows, inner], 0, &strides, 4).unwrap();
            let left =
                Tensor::from_value(crate::execution::Value::alias_layout(base.value(), layout));
            let right = Tensor::from_iter(right_values.iter().copied(), &[inner, cols]).unwrap();
            if tracked {
                (
                    left.requires_grad(true).unwrap(),
                    right.requires_grad(true).unwrap(),
                )
            } else {
                (left, right)
            }
        };

        let (left, right) = make(false);
        let fusion = pair(&runtime, (&left, &right), true);
        let physical_count = |runtime: &Runtime| {
            runtime
                .selected_paths()
                .iter()
                .filter(|path| path.name == "physical_producer")
                .count()
        };

        // Independent forward: out = 2 * left @ right^2.
        let forward = |lhs: &[f32], rhs: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    out[row * cols + col] = 2.0
                        * (0..inner)
                            .map(|depth| {
                                lhs[row * inner + depth]
                                    * rhs[depth * cols + col]
                                    * rhs[depth * cols + col]
                            })
                            .sum::<f32>();
                }
            }
            out
        };

        let expected = forward(&left_values, &right_values);

        runtime.clear_selected_paths();
        let first = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);
        assert_eq!(first.to_vec::<f32>().unwrap(), expected);
        assert_eq!(physical_count(&runtime), 1);

        // Gradient demand arrives after the artifact is cached: complete source composition.
        let (tracked_left, tracked_right) = make(true);
        runtime.clear_selected_paths();

        let output = fusion
            .apply(&runtime, &[&tracked_left, &tracked_right])
            .unwrap()
            .remove(0);

        assert_eq!(physical_count(&runtime), 0);
        assert_eq!(output.to_vec::<f32>().unwrap(), expected);

        let seed = Tensor::ones(&[rows, cols]).unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let grad_left: Vec<f32> = (0..rows * inner)
            .map(|index| {
                let depth = index % inner;
                2.0 * (0..cols)
                    .map(|col| right_values[depth * cols + col].powi(2))
                    .sum::<f32>()
            })
            .collect();
        let grad_right: Vec<f32> = (0..inner * cols)
            .map(|index| {
                let (depth, col) = (index / cols, index % cols);
                4.0 * right_values[depth * cols + col]
                    * (0..rows)
                        .map(|row| left_values[row * inner + depth])
                        .sum::<f32>()
            })
            .collect();

        assert_eq!(
            tracked_left.grad().unwrap().to_vec::<f32>().unwrap(),
            grad_left
        );
        assert_eq!(
            tracked_right.grad().unwrap().to_vec::<f32>().unwrap(),
            grad_right
        );

        // The same compiled artifact, run directly with tracked operands, takes the same route.
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        let (tracked_left, tracked_right) = make(true);
        runtime.clear_selected_paths();
        let output = artifact
            .run(&runtime, &[&tracked_left, &tracked_right])
            .unwrap()
            .remove(0);
        assert_eq!(physical_count(&runtime), 0);

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::ones(&[rows, cols]).unwrap()),
                retain: false,
            })
            .unwrap();
        assert_eq!(
            tracked_left.grad().unwrap().to_vec::<f32>().unwrap(),
            grad_left
        );

        // Untracked demand returns to the physical path and bits.
        runtime.clear_selected_paths();
        let again = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);
        assert_eq!(again.to_vec::<f32>().unwrap(), expected);
        assert_eq!(physical_count(&runtime), 1);
    });
}

/// Schedule-aware scratch reuse over a real physical chain: slots are shared only between
/// closed, disjoint node intervals, results stay exact across reuse, and an invocation that
/// fails before numeric work returns every scratch/lease byte and leaves the artifact usable.
#[test]
fn physical_scratch_reuse_is_interval_disjoint_exact_and_survives_late_failure() {
    use crate::plan::scratch::RequestDisposition;

    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let left =
            Tensor::from_iter((0..65 * 65).map(|i| (i % 5) as f32 * 0.25), &[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
        right.eval().unwrap();
        let unused = failing_external();

        let build = |with_unused: bool| {
            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&left)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            if with_unused {
                // Observed external: its realization error surfaces after scratch is acquired.
                let z = builder.input(spec(&unused)).unwrap();
                builder.operation(Square, &[z]).unwrap();
            }
            let first = builder
                .operation(Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let second = builder
                .operation(Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let sum = builder.operation(Add, &[first, second]).unwrap()[0];
            let tail = builder.operation(Square, &[sum]).unwrap()[0];
            let output = builder.operation(Square, &[tail]).unwrap()[0];
            builder.finish(&[output]).unwrap()
        };

        let fusion = build(false);
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        let schedule = artifact.plan().physical.as_ref().unwrap();
        let plan = &artifact.plan().scratch[0];
        let count = schedule.specs.len();
        let mut producers = vec![None; count];
        for (ordinal, node) in artifact.plan().fusion().unwrap().nodes().iter().enumerate() {
            producers[node.outputs()[0].index()] = Some(ordinal);
        }

        // Closed [first, last] intervals as the planner must have seen them.
        let mut private = Vec::new();
        for (slot, producer) in producers.iter().enumerate() {
            if plan.placements[slot].disposition == RequestDisposition::PrivateScratch {
                let first = producer.expect("private values have producers");
                private.push((
                    plan.placements[slot].slot,
                    first,
                    schedule.last[slot].max(first),
                ));
            }
        }

        for (slot, representation) in schedule.representations.iter().enumerate() {
            let placement = &plan.placements[count + slot];
            if placement.disposition == RequestDisposition::PrivateScratch {
                let representation = representation.as_ref().unwrap();
                private.push((placement.slot, representation.first, representation.last));
            }
        }

        assert!(
            private.len() >= 4,
            "chain must exercise private scratch: {private:?}"
        );

        let mut shared = 0;
        for (index, early) in private.iter().enumerate() {
            for late in &private[index + 1..] {
                if early.0 == late.0 {
                    shared += 1;
                    assert!(
                        early.2 < late.1 || late.2 < early.1,
                        "overlapping intervals share a slot: {early:?} {late:?}"
                    );
                }
            }
        }

        assert!(
            shared > 0,
            "disjoint lifetimes must reuse a slot: {private:?}"
        );

        // Independent exact result: ((2 * left @ ones)^2)^2 with a row-sum per row.
        let left_values = left.to_vec::<f32>().unwrap();
        let expected: Vec<f32> = (0..65 * 65)
            .map(|index| {
                let sum: f32 = (0..65)
                    .map(|depth| left_values[index / 65 * 65 + depth])
                    .sum();
                let twice = sum + sum;
                (twice * twice) * (twice * twice)
            })
            .collect();

        // Settle the pending external's own (failed) realization before the baseline.
        assert!(unused.to_vec::<f32>().is_err());
        runtime.clear_packed_cache();
        runtime.trim_memory();
        let before = runtime.memory_stats().requested_live_bytes();

        for _ in 0..3 {
            let output = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
            assert_eq!(output.to_vec::<f32>().unwrap(), expected);
        }

        // Pending external failure on a second artifact over the same inputs: no scratch leaks.
        let failing = build(true);
        let binding = crate::plan::region::bind_nodes(
            &failing,
            vec![spec(&left), spec(&right), spec(&unused)],
        )
        .unwrap();
        let failing = super::super::compile_physical(&runtime, binding.region(&failing))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        assert!(failing.run(&runtime, &[&left, &right, &unused]).is_err());

        runtime.clear_packed_cache();
        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().requested_live_bytes(), before);

        let output = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);
        assert_eq!(output.to_vec::<f32>().unwrap(), expected);
    });
}

#[test]
fn physical_large_region_replays_with_one_shared_retained_pack() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    // 16 matmuls sharing one retained pack plus 15 adds: 33 specs.
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let left = Tensor::ones(&[65, 65]).unwrap();
        let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
        right.eval().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let (lhs, rhs) = (
            builder.input(spec(&left)).unwrap(),
            builder.input(spec(&right)).unwrap(),
        );
        let mut sum = builder
            .operation(Matmul::new(false, false), &[lhs, rhs])
            .unwrap()[0];

        for _ in 1..16 {
            let product = builder
                .operation(Matmul::new(false, false), &[lhs, rhs])
                .unwrap()[0];
            sum = builder.operation(Add, &[sum, product]).unwrap()[0];
        }

        let fusion = builder.finish(&[sum]).unwrap();
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let artifact = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        let schedule = artifact.plan().physical.as_ref().unwrap();
        assert!(schedule.specs.len() > 16);

        for _ in 0..2 {
            runtime.clear_selected_paths();
            let output = artifact.run(&runtime, &[&left, &right]).unwrap().remove(0);

            assert_eq!(output.to_vec::<f32>().unwrap(), vec![65.0 * 16.0; 65 * 65]);
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "physical_pack" || path.name == "physical_resident")
            );
        }
    });
}
