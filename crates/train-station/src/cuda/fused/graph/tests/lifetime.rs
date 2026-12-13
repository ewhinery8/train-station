//! Graph instance pool on the real driver: eight callers racing for four instances, eviction
//! while a lease is pending, and module teardown.
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::kernel::DispatchMode;

use super::super::*;
use crate::cuda::FusedOptions;
use crate::cuda::context::PENDING;
use crate::cuda::fused::graph::tests::{call, graph_rig, headline, operands, sibling};
use crate::cuda::fused::provider::tests::support::*;
use crate::cuda::fused::provider::tests::{SendFlag, hold};

fn watchdog(flag: usize, stop: &Arc<AtomicBool>, seconds: u64) -> std::thread::JoinHandle<()> {
    let stopped = Arc::clone(stop);
    std::thread::spawn(move || {
        for _ in 0..seconds * 10 {
            if stopped.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        // SAFETY: the flag word outlives this thread (joined before the hold drops).
        unsafe { (flag as *mut u32).write_volatile(1) };
    })
}

#[test]
fn calls_beyond_the_pool_launch_ordinarily_while_four_instances_hold_four_in_flight_users() {
    const THREADS: usize = 8;

    let rig = graph_rig();
    let (provider, probe, context) = (
        rig.provider.clone(),
        Arc::clone(&rig.probe),
        Arc::clone(&rig.provider.context),
    );

    // Every caller parks in its flight's pending window, after its launch is enqueued and
    // before it waits: all eight are in flight at once, so only four can own an instance.
    // (No stream hold: allocating an output blocks behind a running kernel on this driver.)
    let (parked, released) = (AtomicUsize::new(0), AtomicBool::new(false));
    let (held, outputs) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|thread| {
                let (provider, probe, parked, released) = (&provider, &probe, &parked, &released);
                scope.spawn(move || {
                    let (runtime, device) = sibling(provider, probe);
                    runtime.enter(|| {
                        let definition = chain(&runtime, device.identity(), (1, HEADLINE));
                        let compiled = runtime.compile(&definition, served(1)).unwrap();
                        let (tensors, want) = operands(&device, 1000 + 37 * thread, thread);
                        let refs = [&tensors[0], &tensors[1], &tensors[2]];

                        let (arrived, gate) = (
                            SendFlag(parked as *const _ as usize),
                            SendFlag(released as *const _ as usize),
                        );

                        PENDING.with(|slot| {
                            *slot.borrow_mut() = Some(Box::new(move || {
                                // SAFETY: both outlive the scope that joins this thread.
                                let (arrived, gate) = unsafe {
                                    (
                                        &*(arrived.0 as *const AtomicUsize),
                                        &*(gate.0 as *const AtomicBool),
                                    )
                                };

                                arrived.fetch_add(1, Ordering::SeqCst);
                                let deadline = Instant::now() + Duration::from_secs(30);
                                while !gate.load(Ordering::SeqCst) && Instant::now() < deadline {
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                            }))
                        });

                        let out = compiled.apply(&refs).unwrap();
                        (bits(&out[0], &runtime), want)
                    })
                })
            })
            .collect();

        let deadline = Instant::now() + Duration::from_secs(25);
        while parked.load(Ordering::SeqCst) < THREADS && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }

        let held = (
            parked.load(Ordering::SeqCst),
            probe.launches(),
            probe.graph_launches(),
            probe.graph_busy_ordinary(),
            probe.graph_builds(),
            (context.graphs.busy(), context.graphs.live()),
        );

        released.store(true, Ordering::SeqCst);
        let outputs: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();

        (held, outputs)
    });

    assert_eq!(
        held,
        (THREADS, THREADS, 4, 4, 4, (4, 4)),
        "all eight in flight"
    );

    for (got, want) in &outputs {
        assert_same(got, want, "concurrent call");
    }

    assert_eq!(probe.graph_fallbacks(), 0);
    assert_eq!(
        probe.graph_builds(),
        INSTANCES,
        "overflow never built or evicted"
    );
    assert_eq!(context.graphs.violations.load(Ordering::SeqCst), 0);

    // Each caller's module was unloaded with its runtime, after its lease ended.
    drop(rig.runtime);
    assert_eq!(probe.modules_live(), 0);
    assert_eq!(
        (probe.graph_instances_live(), context.graphs.live()),
        (0, 0)
    );
    assert_eq!(probe.inject.destroy_errors.load(Ordering::SeqCst), 0);
}

#[test]
#[allow(clippy::print_stderr)] // Prints the stress-run figures.
fn eight_threads_with_their_own_operands_get_bit_correct_results_and_leak_nothing() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 40;

    let rig = graph_rig();
    let (provider, probe, context) = (
        rig.provider.clone(),
        Arc::clone(&rig.probe),
        Arc::clone(&rig.provider.context),
    );

    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (provider, probe, context) = (&provider, &probe, &context);
            scope.spawn(move || {
                let (runtime, device) = sibling(provider, probe);
                runtime.enter(|| {
                    let definition = chain(&runtime, device.identity(), (1, HEADLINE));
                    let compiled = runtime.compile(&definition, served(1)).unwrap();

                    for round in 0..ROUNDS {
                        // Tails 1..300 alternate the scalar and vector families.
                        let count = 1 + (thread * 131 + round * 17) % 300;
                        let (tensors, want) = operands(&device, count, thread * 1000 + round);
                        let refs = [&tensors[0], &tensors[1], &tensors[2]];
                        let out = compiled.apply(&refs).unwrap();

                        assert_same(
                            &bits(&out[0], &runtime),
                            &want,
                            &format!("{thread}/{round}"),
                        );
                        assert!(probe.graph_instances_live() <= INSTANCES);
                        assert!(context.graphs.live() <= INSTANCES);
                    }
                });
            });
        }
    });

    let calls = THREADS * ROUNDS;
    assert_eq!(probe.launches(), calls);
    assert_eq!(
        probe.graph_launches() + probe.graph_busy_ordinary() + probe.graph_fallbacks(),
        calls,
        "each call took exactly one path"
    );
    assert!(probe.graph_launches() > 0);
    assert_eq!(context.graphs.violations.load(Ordering::SeqCst), 0);
    assert_eq!(context.graphs.busy(), 0);

    eprintln!(
        "stress: graph {} ordinary-busy {} builds {} rebinds {} destroyed {}",
        probe.graph_launches(),
        probe.graph_busy_ordinary(),
        probe.graph_builds(),
        probe.graph_rebinds(),
        probe.graph_destroyed.load(Ordering::SeqCst)
    );

    // Every caller's runtime died with its thread: nothing is left of any module or instance.
    drop(rig.runtime);
    assert_eq!(probe.modules_live(), 0);
    assert_eq!(
        (probe.graph_instances_live(), context.graphs.live()),
        (0, 0),
        "no leak"
    );
    assert_eq!(
        probe.graph_builds.load(Ordering::SeqCst),
        probe.graph_destroyed.load(Ordering::SeqCst)
    );
    assert_eq!(probe.inject.destroy_errors.load(Ordering::SeqCst), 0);
}

#[test]
fn eviction_while_a_graph_lease_is_pending_keeps_module_context_and_instance_until_release() {
    let rig = rig_with_cache(
        FusedOptions::new().with_graphs(true).with_candidates(false),
        DispatchMode::automatic(),
        1,
    );

    let context = Arc::clone(&rig.provider.context);
    let weak = Arc::downgrade(&context);
    let (probe, runtime) = (Arc::clone(&rig.probe), rig.runtime.clone());
    let witnessed = std::cell::Cell::new(false);

    rig.runtime.enter(|| {
        let compiled = headline(&rig);

        // Build the instance, retire it, then hold the stream and call again so a rebound
        // lease is live in the window.
        let (got, want) = call(&rig, &compiled, (4099, 1));
        assert_same(&got, &want, "warm");

        let (tensors, want) = operands(&rig.device, 4099, 2);
        let gate = hold(&context);
        let stop = Arc::new(AtomicBool::new(false));
        let guard = watchdog(gate.flag as usize, &stop, 30);

        let (flag, seen) = (
            SendFlag(gate.flag as usize),
            SendFlag(&witnessed as *const _ as usize),
        );
        let (window_probe, window_runtime, window_context) =
            (Arc::clone(&probe), runtime.clone(), Arc::clone(&context));

        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let before = window_runtime.plan_cache_stats().evictions;

                // A host definition evicts the compiled artifact from the one-entry cache.
                let other = chain(&window_runtime, crate::runtime::CPU_DEVICE, (1, MUL_ADD));
                drop(window_runtime.compile(&other, served(1)).unwrap());
                assert!(
                    window_runtime.plan_cache_stats().evictions > before,
                    "evicted"
                );

                let graphs = &window_context.graphs;
                assert_eq!(graphs.busy(), 1, "the instance is leased");
                assert_eq!(window_probe.modules_live(), 1);
                assert_eq!(window_probe.graph_instances_live(), 1);

                // A competing claim for the same function cannot be given the leased one.
                let (module, function) = graphs.leased().expect("leased instance");
                let claim = graphs.acquire((module, function), None);
                assert!(matches!(claim, Claim::Vacant(_)), "{claim:?}");
                if let Claim::Vacant(index) = claim {
                    graphs.abandon(index);
                }

                // SAFETY: the flag and the cell outlive the call that runs this window.
                unsafe {
                    (flag.0 as *mut u32).write_volatile(1);
                    (*(seen.0 as *const std::cell::Cell<bool>)).set(true);
                }
            }))
        });

        let out = compiled
            .apply(&[&tensors[0], &tensors[1], &tensors[2]])
            .unwrap();

        stop.store(true, Ordering::SeqCst);
        guard.join().unwrap();
        assert!(witnessed.get(), "the pending window opened");
        drop(gate);
        assert_same(&bits(&out[0], &rig.runtime), &want, "held call");
        assert_eq!(probe.graph_rebinds(), 1);
        assert_eq!((probe.graph_launches(), probe.graph_builds()), (2, 1));

        drop(out);
        assert_eq!(
            rig.provider.context.graphs.busy(),
            0,
            "released at retirement"
        );
        assert_eq!(
            probe.graph_instances_live(),
            1,
            "free instance outlives the call"
        );

        drop(compiled);
        assert_eq!(probe.modules_live(), 0, "last owner unloaded the module");
        assert_eq!(
            (
                probe.graph_instances_live(),
                rig.provider.context.graphs.live()
            ),
            (0, 0),
            "the instance went first, with its module"
        );
    });

    assert_eq!(
        probe.graph_builds.load(Ordering::SeqCst),
        probe.graph_destroyed.load(Ordering::SeqCst)
    );
    assert_eq!(probe.inject.destroy_errors.load(Ordering::SeqCst), 0);

    drop((rig.runtime, runtime, rig.provider, context));
    assert!(
        weak.upgrade().is_none(),
        "the context is released after the last owner"
    );
}

#[test]
fn unloading_a_module_destroys_its_free_instances_first_and_other_modules_keep_theirs() {
    // A one-entry plan cache: compiling the second evicts the first, so a handle is the only
    // other owner.
    let rig = rig_with_cache(
        FusedOptions::new().with_graphs(true).with_candidates(false),
        DispatchMode::automatic(),
        1,
    );
    let probe = &rig.probe;
    rig.runtime.enter(|| {
        let first = headline(&rig);
        let second = {
            let definition = chain(&rig.runtime, rig.device.identity(), (1, MUL_ADD));
            rig.runtime.compile(&definition, served(1)).unwrap()
        };

        for compiled in [&first, &second] {
            let (tensors, _) = operands(&rig.device, 64, 1);
            let out = compiled
                .apply(&[&tensors[0], &tensors[1], &tensors[2]])
                .unwrap();
            let _ = bits(&out[0], &rig.runtime);
        }

        assert_eq!(
            (
                probe.modules_live(),
                probe.graph_instances_live(),
                rig.provider.context.graphs.live()
            ),
            (2, 2, 2)
        );

        drop(first);
        assert_eq!(probe.modules_live(), 1);
        assert_eq!(
            (
                probe.graph_instances_live(),
                rig.provider.context.graphs.live()
            ),
            (1, 1),
            "one module's instance destroyed, the other kept"
        );

        let (tensors, want) = operands(&rig.device, 64, 3);
        let out = second
            .apply(&[&tensors[0], &tensors[1], &tensors[2]])
            .unwrap();
        let got = bits(&out[0], &rig.runtime);
        assert_eq!(got.len(), want.len());

        drop(second);
    });
    drop(rig.runtime);
    assert_eq!(
        (
            probe.modules_live(),
            probe.graph_instances_live(),
            rig.provider.context.graphs.live()
        ),
        (0, 0, 0)
    );
    assert_eq!(probe.inject.destroy_errors.load(Ordering::SeqCst), 0);

    // The context is still sound after the unloads.
    let _current = rig.provider.context.enter().unwrap();
    // SAFETY: the context is current.
    assert_eq!(unsafe { ffi::cuCtxSynchronize() }, 0);
}
