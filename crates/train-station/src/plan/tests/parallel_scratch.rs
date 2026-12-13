//! Same-artifact invocation overlap, reentry, and all-access retirement.
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

use crate::memory::{AllocationRequest, MemoryPolicy, RipTrack, tests::scratch_probe};
use crate::operation::TensorSpec;
use crate::plan::{Executable, Fusion};
use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use crate::{BuiltinCpuProvider, DeviceInstance, Runtime, Tensor};

fn isolate(name: &str) -> bool {
    crate::runtime::tests::support::run_in_child(
        ("TS_SCRATCH_CASE", name),
        &format!("plan::tests::parallel_scratch::{name}"),
    )
}

fn options(caller: bool) -> CpuExecutionOptions {
    CpuExecutionOptions::new()
        .with_max_workers(2)
        .with_threading(if caller {
            CpuThreading::CallerOnly
        } else {
            CpuThreading::HelpersAllowed
        })
}

fn runtime(caller: bool) -> Runtime {
    Runtime::builder()
        .cpu_execution(options(caller))
        .cpu_features(CpuFeatures::none())
        .memory_policy(MemoryPolicy::bounded(1 << 20, 1 << 18).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn artifact(runtime: &Runtime, physical: bool) -> Arc<Executable> {
    runtime.enter(|| {
        if physical {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();

            let spec = |tensor: &Tensor| {
                TensorSpec::new(
                    tensor.dtype().identity(),
                    tensor.layout().clone(),
                    tensor.device().identity(),
                )
            };

            let mut builder = Fusion::builder(runtime);
            let x = builder.input(spec(&left)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            let first = builder
                .operation(crate::ops::Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let second = builder
                .operation(crate::ops::Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let sum = builder
                .operation(crate::ops::Add, &[first, second])
                .unwrap()[0];
            let source = builder.finish(&[sum]).unwrap();

            let binding =
                super::super::region::bind_nodes(&source, vec![spec(&left), spec(&right)]).unwrap();
            let plan = super::super::layout::compile_physical(runtime, binding.region(&source))
                .unwrap()
                .unwrap();

            assert!(plan.physical.is_some());

            plan.into_executable(runtime).unwrap()
        } else {
            let input = Tensor::ones(&[4097]).unwrap();
            let output = input.square().unwrap().square().unwrap().square().unwrap();
            let (artifact, _) = super::super::make_up(output.value()).expect("real tiled chain");
            assert!(artifact.plan().tiled.is_some());
            artifact
        }
    })
}

fn invoke(artifact: &Arc<Executable>, runtime: &Runtime, factor: f32) {
    runtime.enter(|| {
        let inputs: Vec<_> = artifact
            .plan()
            .inputs()
            .iter()
            .enumerate()
            .map(|(index, spec)| {
                let tensor = Tensor::from_iter(
                    std::iter::repeat_n(
                        if index == 0 { factor } else { 1.0f32 },
                        spec.layout.numel(),
                    ),
                    spec.shape(),
                )
                .unwrap();
                if spec.layout.is_contiguous() {
                    tensor
                } else {
                    tensor.transpose(0, 1).unwrap()
                }
            })
            .collect();

        let outputs = artifact
            .run(runtime, &inputs.iter().collect::<Vec<_>>())
            .unwrap();

        let expected = if artifact.plan().physical.is_some() {
            130.0 * factor
        } else {
            factor.powi(8)
        };

        assert!(
            outputs[0]
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == expected.to_bits())
        );
    });
}

fn placement_count(artifact: &Executable) -> usize {
    artifact.plan().scratch[0].placements.len()
}

#[test]
fn same_executable_overlaps_on_two_owners_under_pressure() {
    if isolate("same_executable_overlaps_on_two_owners_under_pressure") {
        return;
    }

    for caller in [true, false] {
        for physical in [false, true] {
            let runtime = runtime(caller);
            let artifact = artifact(&runtime, physical);
            let pool = Arc::clone(runtime.pool());
            runtime.trim_memory();

            // Leave a small, fixed shared budget for both complete invocations.
            let pressure = pool
                .checkout_unique(&AllocationRequest {
                    kind: crate::runtime::MemoryKind::Host,
                    bytes: (1 << 20) - (1 << 18),
                    alignment: 64,
                    device: DeviceInstance::HOST_CPU,
                })
                .unwrap();

            let before = pool.memory_stats().requested_live_bytes();
            let (send, receive) = mpsc::channel::<Vec<(usize, usize)>>();
            let release = Arc::new(Barrier::new(3));

            std::thread::scope(|scope| {
                for factor in [0.5f32, -1.0] {
                    let send = send.clone();
                    let artifact = Arc::clone(&artifact);
                    let catalog = Arc::clone(runtime.catalog());
                    let pool = Arc::clone(&pool);
                    let release = Arc::clone(&release);

                    scope.spawn(move || {
                        let owner = Runtime::from_shared(catalog, pool, options(caller)).unwrap();
                        let count = placement_count(&artifact);

                        scratch_probe::observe(
                            Rc::new(move |frame| {
                                send.send(scratch_probe::regions(frame, count)).unwrap();
                                release.wait();
                            }),
                            || invoke(&artifact, &owner, factor),
                        );
                    });
                }

                let first = receive.recv_timeout(Duration::from_secs(5)).unwrap();
                let second = receive.recv_timeout(Duration::from_secs(5)).unwrap();

                scratch_probe::disjoint(&first, &second);
                assert!(catch_unwind(|| scratch_probe::disjoint(&first, &first)).is_err());
                assert!(pool.memory_stats().backing_charge() <= 1 << 20);

                release.wait();
            });

            assert_eq!(pool.memory_stats().requested_live_bytes(), before);

            drop(pressure);
            pool.trim_ready();
            assert_eq!(pool.memory_stats().backing_charge(), 0);
            assert_eq!(pool.memory_stats().installed_backing(), 0);
        }
    }
}

#[test]
fn same_owner_reentry_keeps_outer_frame_under_scarce_grant() {
    if isolate("same_owner_reentry_keeps_outer_frame_under_scarce_grant") {
        return;
    }

    for physical in [false, true] {
        let runtime = runtime(false);
        let artifact = artifact(&runtime, physical);
        let count = placement_count(&artifact);
        let outer = Rc::new(RefCell::new(Vec::new()));
        let calls = Rc::new(Cell::new(0));

        let observer = {
            let (runtime, artifact) = (runtime.clone(), Arc::clone(&artifact));
            let (outer, calls) = (Rc::clone(&outer), Rc::clone(&calls));
            Rc::new(move |frame: &RipTrack<'_>| {
                let regions = scratch_probe::regions(frame, count);
                let ordinal = calls.replace(calls.get() + 1);

                if ordinal == 0 {
                    outer.replace(regions);
                    invoke(&artifact, &runtime, 0.5);
                } else {
                    assert_eq!(ordinal, 1);
                    scratch_probe::disjoint(&outer.borrow(), &regions);
                }
            })
        };

        runtime
            .cpu_executor()
            .scoped(1, |grant| {
                assert_eq!(grant.team_size(), 1);
                scratch_probe::observe(observer, || invoke(&artifact, &runtime, -1.0));
            })
            .unwrap();

        assert_eq!(
            calls.get(),
            2,
            "both invocations must really acquire scratch"
        );

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    }
}

#[test]
fn acquisition_panic_releases_only_failed_invocation() {
    if isolate("acquisition_panic_releases_only_failed_invocation") {
        return;
    }

    for physical in [false, true] {
        let runtime = runtime(true);
        let artifact = artifact(&runtime, physical);
        let count = placement_count(&artifact);
        let calls = Rc::new(Cell::new(0));

        let observer = {
            let (runtime, artifact) = (runtime.clone(), Arc::clone(&artifact));
            let calls = Rc::clone(&calls);
            Rc::new(move |frame: &RipTrack<'_>| {
                calls.set(calls.get() + 1);
                let outer = scratch_probe::regions(frame, count);
                let before = runtime.memory_stats().requested_live_bytes();

                let failed = catch_unwind(AssertUnwindSafe(|| {
                    scratch_probe::observe(
                        Rc::new(move |nested| {
                            scratch_probe::disjoint(&outer, &scratch_probe::regions(nested, count));
                            panic!("cancel the nested invocation before publication");
                        }),
                        || invoke(&artifact, &runtime, 0.5),
                    );
                }));

                assert!(failed.is_err());
                assert_eq!(runtime.memory_stats().requested_live_bytes(), before);
            })
        };

        scratch_probe::observe(observer, || invoke(&artifact, &runtime, -1.0));
        assert_eq!(calls.get(), 1);
        invoke(&artifact, &runtime, 0.5);

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    }
}

#[test]
#[cfg(feature = "parallel")]
fn output_ready_cancel_and_panic_wait_for_last_scratch_reader() {
    if isolate("output_ready_cancel_and_panic_wait_for_last_scratch_reader") {
        return;
    }

    for panic in [false, true] {
        let runtime = runtime(false);
        let artifact = artifact(&runtime, true);
        let plan = &artifact.plan().scratch[0];
        assert!(plan.slots.len() >= 2);

        let pool = Arc::clone(runtime.pool());
        runtime.trim_memory();
        pool.set_limits(1 << 20, 0);
        let before = pool.memory_stats();

        let completed = std::sync::atomic::AtomicBool::new(false);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let release = Barrier::new(2);
        let (send, receive) = mpsc::channel::<Vec<(usize, usize)>>();
        let executor = crate::runtime::CpuExecutor::isolated(options(false)).unwrap();

        std::thread::scope(|scope| {
            let controller_pool = Arc::clone(&pool);
            let (completed, cancel, release) = (&completed, &cancel, &release);

            let controller = scope.spawn(move || {
                let pool = controller_pool;

                // Rank zero has made its output ready, but rank one still reads.
                let live = receive.recv_timeout(Duration::from_secs(5)).unwrap();
                let baseline = pool.memory_stats();
                assert!(baseline.requested_live_bytes() > 0);
                cancel.store(true, std::sync::atomic::Ordering::Release);

                // Prove an actual partial split checkout, not just a rejected
                // first reservation: one slot fits, but the full frame does not.
                let slot = plan.slots[0];
                let sample = pool
                    .checkout_unique(&AllocationRequest {
                        kind: crate::runtime::MemoryKind::Host,
                        bytes: slot.bytes,
                        alignment: slot.alignment,
                        device: DeviceInstance::HOST_CPU,
                    })
                    .unwrap();
                let charge = sample.charge();
                drop(sample);

                let allocations = pool.diagnostics().upstream;
                pool.set_limits(baseline.backing_charge() + charge, 0);

                assert!(RipTrack::acquire(plan, &pool, DeviceInstance::HOST_CPU).is_err());
                assert!(pool.diagnostics().upstream > allocations);
                assert_eq!(pool.memory_stats(), baseline);

                pool.set_limits(1 << 20, 0);
                for _ in 0..8 {
                    let temporary =
                        RipTrack::acquire(plan, &pool, DeviceInstance::HOST_CPU).unwrap();
                    scratch_probe::disjoint(
                        &live,
                        &scratch_probe::regions(&temporary, plan.placements.len()),
                    );
                }

                assert!(!completed.load(std::sync::atomic::Ordering::Acquire));
                assert_eq!(pool.memory_stats(), baseline);

                release.wait();
            });

            let failed = catch_unwind(AssertUnwindSafe(|| {
                executor
                    .scoped(2, |grant| {
                        assert_eq!(grant.team_size(), 2);

                        // Real split acquisition stays owned until grant.run drains.
                        scratch_probe::fail_next_allocation(&pool);
                        let frame =
                            RipTrack::acquire(plan, &pool, DeviceInstance::HOST_CPU).unwrap();

                        let index = plan
                            .placements
                            .iter()
                            .position(|placement| {
                                placement.disposition
                                    == super::super::scratch::RequestDisposition::PrivateScratch
                            })
                            .unwrap();

                        // SAFETY: initialize this exclusive region before workers read;
                        // only rank one reads it and every rank joins before frame drop.
                        let (pointer, bytes) = unsafe { frame.region(index) }.unwrap();

                        // SAFETY: complete unique bounded initialization.
                        unsafe {
                            pointer.write_bytes(0x59, bytes);
                        }

                        grant
                            .run(|rank| {
                                if rank == 0 {
                                    send.send(scratch_probe::regions(
                                        &frame,
                                        plan.placements.len(),
                                    ))
                                    .unwrap();
                                    assert!(
                                        !panic,
                                        "injected rank-zero panic after output readiness"
                                    );
                                } else {
                                    release.wait();

                                    // SAFETY: frame still owns initialized storage through
                                    // the joined job; cancellation did not retire it.
                                    let (pointer, bytes) = unsafe { frame.region(index) }.unwrap();

                                    // SAFETY: immutable initialized span, no concurrent writer.
                                    let initialized =
                                        unsafe { std::slice::from_raw_parts(pointer, bytes) };
                                    assert!(initialized.iter().all(|byte| *byte == 0x59));
                                    completed.store(true, std::sync::atomic::Ordering::Release);
                                }
                            })
                            .unwrap();

                        assert!(cancel.load(std::sync::atomic::Ordering::Acquire));

                        Err::<(), _>(crate::TensorError::new(
                            crate::ErrorKind::Execution,
                            "cancelled after joined CPU access",
                        ))
                    })
                    .unwrap()
            }));

            controller.join().unwrap();

            if panic {
                assert!(failed.is_err());
            } else {
                assert_eq!(
                    failed.unwrap().unwrap_err().kind(),
                    crate::ErrorKind::Execution
                );
            }
        });

        assert!(completed.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(pool.memory_stats(), before);

        invoke(&artifact, &runtime, 0.5);
        runtime.trim_memory();
        assert_eq!(pool.memory_stats().backing_charge(), 0);
    }
}
