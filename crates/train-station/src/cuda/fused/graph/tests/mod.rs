//! Graph instance pool: exclusivity of the state machine, then the real driver on rebind and
//! build failure, reentry and post-launch failure. Concurrency and lifetimes are in
//! `graph_lifetime_tests`.
pub(super) mod lifetime;

use crate::kernel::DispatchMode;
use crate::plan::Executable;
use crate::runtime::{CpuExecutionOptions, CpuThreading};
use crate::{BuiltinCpuProvider, DeviceInstance, ErrorKind, Runtime, Tensor};

use super::*;
use crate::cuda::FusedOptions;
use crate::cuda::context::PENDING;
pub(crate) use crate::cuda::fused::provider::tests::support::*;
use crate::cuda::{CudaFusedProvider, CudaProvider, FusedProbe};

pub(crate) fn graph_rig() -> Rig {
    rig(
        FusedOptions::new().with_graphs(true).with_candidates(false),
        DispatchMode::automatic(),
    )
}

pub(crate) fn headline(rig: &Rig) -> Arc<Executable> {
    let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
    rig.runtime.compile(&definition, served(1)).unwrap()
}

/// Inputs of `count` rows (the salt varies the values) and the bits `HEADLINE` must produce.
pub(crate) fn operands(
    device: &DeviceInstance,
    count: usize,
    salt: usize,
) -> ([Tensor; 3], Vec<u32>) {
    let cols = columns(3, count, salt);
    let want = (0..count)
        .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
        .collect();
    ([0, 1, 2].map(|column| on(device, &cols[column])), want)
}

pub(crate) fn call(
    rig: &Rig,
    compiled: &Arc<Executable>,
    (count, salt): (usize, usize),
) -> (Vec<u32>, Vec<u32>) {
    let (tensors, want) = operands(&rig.device, count, salt);
    let out = compiled
        .apply(&[&tensors[0], &tensors[1], &tensors[2]])
        .unwrap();
    (bits(&out[0], &rig.runtime), want)
}

/// A runtime of its own over the shared context: tensors and executables are single-threaded,
/// so concurrent callers each build one and compete for the context's instance pool.
pub(crate) fn sibling(
    provider: &CudaProvider,
    probe: &Arc<FusedProbe>,
) -> (Runtime, DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let device = provider.install_device(&mut builder).unwrap();

    let fused = CudaFusedProvider::try_new(provider)
        .unwrap()
        .options(FusedOptions::new().with_graphs(true))
        .unwrap()
        .with_probe(Arc::clone(probe));

    (builder.install(fused).unwrap().build().unwrap(), device)
}

// Test-only views of the pool.
impl GraphPool {
    /// Instances that exist (any state but `Empty`).
    pub(crate) fn live(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state.load(Ordering::Acquire) != EMPTY)
            .count()
    }

    /// Instances currently leased to an invocation.
    pub(crate) fn busy(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state.load(Ordering::Acquire) == BUSY)
            .count()
    }

    /// The module and function of the first leased instance.
    pub(crate) fn leased(&self) -> Option<(u64, usize)> {
        self.slots
            .iter()
            .find(|slot| slot.state.load(Ordering::Acquire) == BUSY)
            .map(|slot| {
                (
                    slot.module.load(Ordering::Relaxed),
                    slot.function.load(Ordering::Relaxed),
                )
            })
    }

    /// Makes slot `index` an instance of `(module, function)` in `state`, without driver
    /// handles (nothing to destroy), for state-machine tests.
    pub(crate) fn seed(&self, (index, state): (usize, u8), (module, function): (u64, usize)) {
        let slot = &self.slots[index];
        slot.module.store(module, Ordering::Relaxed);
        slot.function.store(function, Ordering::Relaxed);
        slot.state.store(state, Ordering::Release);
    }

    /// Returns a `Vacant` slot that was not built into.
    pub(crate) fn abandon(&self, index: usize) {
        self.ended(index);
        self.slots[index].state.store(EMPTY, Ordering::Release);
    }
}

#[test]
fn claims_prefer_a_matching_free_instance_then_empty_then_evict_and_never_a_held_one() {
    let pool = GraphPool::new();
    assert_eq!(pool.acquire((1, 10), None), Claim::Vacant(0));
    pool.seed((0, BUSY), (1, 10));
    assert_eq!(
        pool.acquire((1, 10), None),
        Claim::Vacant(1),
        "leased: not shared"
    );
    pool.seed((1, BUSY), (1, 10));
    pool.free(0);
    assert_eq!(pool.acquire((1, 10), None), Claim::Reused(0));
    assert_eq!(
        pool.acquire((1, 20), None),
        Claim::Vacant(2),
        "other function: own slot"
    );
    pool.seed((2, BUSY), (1, 20));
    assert_eq!(
        pool.acquire((2, 10), None),
        Claim::Vacant(3),
        "other module: own slot"
    );
    pool.seed((3, BUSY), (2, 10));
    assert_eq!(pool.acquire((3, 10), None), Claim::Exhausted, "all leased");
    pool.free(1);
    pool.free(3);

    // No match and no empty slot: a free instance of something else is evicted.
    assert_eq!(pool.acquire((3, 10), None), Claim::Vacant(1));
    pool.seed((1, BUSY), (3, 10));
    assert_eq!(pool.acquire((2, 10), None), Claim::Reused(3));
    assert_eq!((pool.busy(), pool.live()), (4, 4));
}

#[test]
#[allow(clippy::print_stderr)] // Prints the contended-run figures.
fn state_machine_gives_each_instance_one_user_under_contention() {
    const THREADS: usize = 8;

    let pool = GraphPool::new();
    let users: [AtomicUsize; INSTANCES] = std::array::from_fn(|_| AtomicUsize::new(0));
    let (served, refused) = (AtomicUsize::new(0), AtomicUsize::new(0));

    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (pool, users, served, refused) = (&pool, &users, &served, &refused);
            scope.spawn(move || {
                // Two modules compete, so claims reuse, take empty slots and evict.
                let identity = (1 + (thread % 2) as u64, 7);
                for _ in 0..50_000 {
                    let index = match pool.acquire(identity, None) {
                        Claim::Reused(index) => index,
                        Claim::Vacant(index) => {
                            pool.seed((index, BUSY), identity);
                            index
                        }
                        Claim::Exhausted => {
                            refused.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };

                    assert_eq!(users[index].fetch_add(1, Ordering::SeqCst), 0, "two users");
                    served.fetch_add(1, Ordering::Relaxed);
                    std::hint::spin_loop();
                    users[index].fetch_sub(1, Ordering::SeqCst);
                    pool.free(index);
                }
            });
        }
    });

    assert!(served.load(Ordering::Relaxed) > 0 && pool.busy() == 0);
    assert_eq!(
        pool.violations.load(Ordering::SeqCst),
        0,
        "a slot had two holders"
    );

    // Not an assertion about timing: only that the contended run exercised both outcomes.
    eprintln!(
        "pool contention: served {} refused {}",
        served.load(Ordering::Relaxed),
        refused.load(Ordering::Relaxed)
    );
}

/// Releases a held stream after `seconds` unless stopped: a window that never opens must not
/// hang the run.
#[test]
fn a_reentrant_call_in_the_pending_window_never_rebinds_the_instance_in_flight() {
    // One executable, one thread: the only way two invocations of one module overlap. The
    // outer call's instance is leased while the inner call runs, so the inner call must get
    // an instance of its own, and both must be bit-correct.
    let rig = graph_rig();
    let probe = Arc::clone(&rig.probe);
    let context = Arc::clone(&rig.provider.context);

    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        let (got, want) = call(&rig, &compiled, (2048, 1));
        assert_same(&got, &want, "warm");

        let (outer, outer_want) = operands(&rig.device, 3000, 2);
        let (inner, inner_want) = operands(&rig.device, 3000, 3);
        let seen = std::rc::Rc::new(std::cell::RefCell::new(None));
        let (window_compiled, window_runtime, window_seen) = (
            Arc::clone(&compiled),
            rig.runtime.clone(),
            std::rc::Rc::clone(&seen),
        );
        let (window_probe, window_context) = (Arc::clone(&probe), Arc::clone(&context));

        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                assert_eq!(window_context.graphs.busy(), 1, "the outer lease is live");
                let out = window_compiled
                    .apply(&[&inner[0], &inner[1], &inner[2]])
                    .unwrap();
                let bits_of_inner = bits(&out[0], &window_runtime);
                *window_seen.borrow_mut() = Some((
                    bits_of_inner,
                    window_probe.graph_builds(),
                    window_probe.graph_launches(),
                    window_probe.graph_busy_ordinary(),
                ));
            }))
        });

        let out = compiled.apply(&[&outer[0], &outer[1], &outer[2]]).unwrap();
        assert_same(&bits(&out[0], &rig.runtime), &outer_want, "outer");

        let (inner_bits, builds, launches, busy_ordinary) =
            seen.borrow_mut().take().expect("the window ran");
        assert_same(&inner_bits, &inner_want, "inner");

        // The warm call built one instance; the inner call found it leased and built another.
        assert_eq!((builds, launches, busy_ordinary), (2, 3, 0));
        assert_eq!((context.graphs.busy(), context.graphs.live()), (0, 2));
        assert_eq!(context.graphs.violations.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn a_rejected_rebind_destroys_the_instance_runs_one_ordinary_launch_and_recaptures() {
    let rig = graph_rig();
    let probe = &rig.probe;
    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        let (got, want) = call(&rig, &compiled, (4096, 1));
        assert_same(&got, &want, "first");

        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_launches(),
                rig.provider.context.graphs.live()
            ),
            (1, 1, 1)
        );

        probe.inject.bad_update.store(true, Ordering::SeqCst);
        let (got, want) = call(&rig, &compiled, (4096, 2));
        assert_same(&got, &want, "ordinary after the rejected rebind");
        assert_eq!(
            (
                probe.launches(),
                probe.graph_launches(),
                probe.graph_rebinds(),
                probe.graph_fallbacks()
            ),
            (2, 1, 0, 1),
            "one more kernel launch, none through a graph"
        );
        assert_eq!(
            (
                probe.graph_instances_live(),
                rig.provider.context.graphs.live()
            ),
            (0, 0),
            "destroyed"
        );

        probe.inject.bad_update.store(false, Ordering::SeqCst);
        let (got, want) = call(&rig, &compiled, (4096, 3));
        assert_same(&got, &want, "recaptured");
        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_launches(),
                probe.graph_rebinds()
            ),
            (2, 2, 0)
        );

        let (got, want) = call(&rig, &compiled, (4096, 4));
        assert_same(&got, &want, "rebound again");
        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_launches(),
                probe.graph_rebinds()
            ),
            (2, 3, 1)
        );
    });

    assert_eq!(probe.inject.destroy_errors.load(Ordering::SeqCst), 0);
}

#[test]
fn a_rejected_build_leaves_no_instance_and_the_call_runs_ordinarily() {
    let rig = graph_rig();
    let probe = &rig.probe;
    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        probe.inject.bad_build.store(true, Ordering::SeqCst);
        let (got, want) = call(&rig, &compiled, (777, 1));
        assert_same(&got, &want, "ordinary after the rejected build");

        assert_eq!(
            (
                probe.launches(),
                probe.graph_launches(),
                probe.graph_builds(),
                probe.graph_fallbacks()
            ),
            (1, 0, 0, 1)
        );
        assert_eq!(
            rig.provider.context.graphs.live(),
            0,
            "the slot is empty again"
        );

        probe.inject.bad_build.store(false, Ordering::SeqCst);
        let (got, want) = call(&rig, &compiled, (777, 2));
        assert_same(&got, &want, "built");

        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_launches(),
                rig.provider.context.graphs.live()
            ),
            (1, 1, 1)
        );
    });
}

#[test]
fn post_launch_failures_are_terminal_never_replayed_and_leak_no_instance() {
    let rig = graph_rig();
    let probe = &rig.probe;
    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        let (got, want) = call(&rig, &compiled, (5000, 1));
        assert_same(&got, &want, "first");

        let (tensors, want) = operands(&rig.device, 5000, 2);
        let refs = [&tensors[0], &tensors[1], &tensors[2]];

        // Failure after the graph was launched: the flight drains, the error surfaces once,
        // and no second launch of any kind follows.
        probe
            .inject
            .fail_after_enqueue
            .store(true, Ordering::SeqCst);
        let error = compiled.apply(&refs).expect_err("post-enqueue failure");
        assert!(
            error
                .message()
                .contains("injected failure after the kernel"),
            "{error}"
        );
        assert_eq!(
            (
                probe.launches(),
                probe.graph_launches(),
                probe.graph_fallbacks()
            ),
            (2, 2, 0)
        );
        assert_eq!(
            rig.provider.context.graphs.busy(),
            0,
            "the lease ended after the drain"
        );

        probe
            .inject
            .fail_after_enqueue
            .store(false, Ordering::SeqCst);
        let out = compiled.apply(&refs).unwrap();
        assert_same(
            &bits(&out[0], &rig.runtime),
            &want,
            "same instance rebound after the failure",
        );

        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_rebinds(),
                probe.graph_launches()
            ),
            (1, 2, 3)
        );

        // The driver rejects the graph launch itself: terminal, the doomed instance is
        // destroyed after the drain, and the call is not retried as an ordinary launch.
        probe.inject.bad_graph_launch.store(true, Ordering::SeqCst);
        let error = compiled.apply(&refs).expect_err("rejected graph launch");
        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().contains("launch graph failed"), "{error}");
        assert_eq!(
            (
                probe.launches(),
                probe.graph_launches(),
                probe.graph_fallbacks()
            ),
            (3, 3, 0)
        );
        assert_eq!(
            (
                probe.graph_instances_live(),
                rig.provider.context.graphs.live()
            ),
            (0, 0)
        );

        probe.inject.bad_graph_launch.store(false, Ordering::SeqCst);
        let out = compiled.apply(&refs).unwrap();
        assert_same(
            &bits(&out[0], &rig.runtime),
            &want,
            "rebuilt after the failure",
        );

        assert_eq!(
            (
                probe.graph_builds(),
                probe.graph_launches(),
                rig.provider.context.graphs.live()
            ),
            (2, 4, 1)
        );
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
}
