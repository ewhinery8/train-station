//! Address-bound CUDA graph instances for generated kernels.
//!
//! A [`GraphPool`] lives in each [`Context`] (never in an `Executable`): a fixed array of
//! instances, each one graph with one kernel node, instantiated for one module function.
//! An instance serves one in-flight invocation at a time. The invocation rebinds the node to
//! its own operand addresses and extent (`cuGraphExecKernelNodeSetParams_v2`), launches the
//! executable on the context stream and keeps a [`Lease`] in its flight, so the slot becomes
//! reusable only after the flight's event fence. Anything the pool cannot serve (every
//! instance in flight, a failed build or rebind) runs as one ordinary `cuLaunchKernel`; a
//! failure after the launch started is terminal and never replayed.
//!
//! Slot states move only by compare-and-swap, and whoever wins a transition owns the slot's
//! handles exclusively until it publishes the next state with release ordering:
//! `Empty -> Building -> Busy`, `Busy -> Free` (lease dropped after the fence), `Free -> Busy`
//! (reuse) and `Free -> Building` (eviction or module teardown). The handles are plain atomics
//! read relaxed by the owner; the state transitions order them.
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use crate::TensorError;
use crate::cuda::context::{Context, Flight};
use crate::cuda::ffi::{self, Handle, KernelNodeParams, check};
use crate::cuda::fused::module::GeneratedModule;
use crate::cuda::fused::probe::FusedProbe;

/// Instances per context.
pub(crate) const INSTANCES: usize = 4;
/// Estimate (the driver reports no figure) of host and device memory one instance keeps:
/// the graph, its executable and the uploaded node.
pub(crate) const INSTANCE_ESTIMATE: usize = 16 * 1024;
/// Bytes of instance estimate a context may hold.
pub(crate) const BUDGET: usize = 256 * 1024;
const _: () = assert!(INSTANCES * INSTANCE_ESTIMATE <= BUDGET);

const EMPTY: u8 = 0;
const FREE: u8 = 1;
const BUSY: u8 = 2;
const BUILDING: u8 = 3;

/// One instance: graph, executable, its single kernel node and the function it launches.
#[derive(Debug)]
struct Slot {
    state: AtomicU8,
    /// Identity of the owning [`GeneratedModule`]; zero when no instance exists.
    module: AtomicU64,
    function: AtomicUsize,
    graph: AtomicUsize,
    exec: AtomicUsize,
    node: AtomicUsize,
    /// Set by the lease holder when the instance must not be reused (a failed launch).
    doomed: AtomicBool,
    /// Test-only witness of the exclusivity contract: current holders of this slot.
    #[cfg(test)]
    holders: AtomicUsize,
}

impl Slot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(EMPTY),
            module: AtomicU64::new(0),
            function: AtomicUsize::new(0),
            graph: AtomicUsize::new(0),
            exec: AtomicUsize::new(0),
            node: AtomicUsize::new(0),
            doomed: AtomicBool::new(false),
            #[cfg(test)]
            holders: AtomicUsize::new(0),
        }
    }

    /// Takes the slot from `from` to `to`; on success the caller owns it.
    fn claim(&self, from: u8, to: u8) -> bool {
        self.state
            .compare_exchange(from, to, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    fn holds(&self, module: u64, function: usize) -> bool {
        self.module.load(Ordering::Relaxed) == module
            && self.function.load(Ordering::Relaxed) == function
    }
}

/// What [`GraphPool::acquire`] granted. `Reused` and `Vacant` are owned by the caller.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Claim {
    /// A built instance for this function: rebind it.
    Reused(usize),
    /// An empty slot to build into.
    Vacant(usize),
    /// Every instance is in flight or being built.
    Exhausted,
}

/// The per-context instance pool.
#[derive(Debug)]
pub(crate) struct GraphPool {
    slots: [Slot; INSTANCES],
    /// Test-only: grants of a slot that already had a holder (must stay zero).
    #[cfg(test)]
    pub(crate) violations: AtomicUsize,
}

impl GraphPool {
    pub(crate) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot::new()),
            #[cfg(test)]
            violations: AtomicUsize::new(0),
        }
    }

    /// Records that `index` was granted to a caller.
    #[inline(always)]
    fn granted(&self, index: usize) -> usize {
        #[cfg(test)]
        if self.slots[index].holders.fetch_add(1, Ordering::SeqCst) != 0 {
            self.violations.fetch_add(1, Ordering::SeqCst);
        }
        index
    }

    /// Records that the holder of `index` is done with it.
    #[inline(always)]
    fn ended(&self, index: usize) {
        #[cfg(test)]
        self.slots[index].holders.fetch_sub(1, Ordering::SeqCst);
        #[cfg(not(test))]
        let _ = index;
    }

    /// A free instance of `(module, function)`, else an empty slot, else a free instance of
    /// anything else (destroyed here, the caller rebuilds into it). The context must be
    /// current. Never returns a slot another invocation holds.
    pub(crate) fn acquire(
        &self,
        (module, function): (u64, usize),
        probe: Option<&Arc<FusedProbe>>,
    ) -> Claim {
        for (index, slot) in self.slots.iter().enumerate() {
            if slot.state.load(Ordering::Acquire) == FREE
                && slot.holds(module, function)
                && slot.claim(FREE, BUSY)
            {
                // Between the check and the claim the slot may have been evicted and
                // rebuilt for something else; the claim fixes its contents.
                if slot.holds(module, function) {
                    return Claim::Reused(self.granted(index));
                }
                slot.state.store(FREE, Ordering::Release);
            }
        }
        for (index, slot) in self.slots.iter().enumerate() {
            if slot.claim(EMPTY, BUILDING) {
                return Claim::Vacant(self.granted(index));
            }
        }
        for (index, slot) in self.slots.iter().enumerate() {
            if slot.state.load(Ordering::Acquire) == FREE
                && !slot.holds(module, function)
                && slot.claim(FREE, BUILDING)
            {
                self.destroy_owned(index, probe);
                return Claim::Vacant(self.granted(index));
            }
        }
        Claim::Exhausted
    }

    /// Builds the instance in a `Vacant` slot with `node`'s binding; on success the slot is
    /// `Busy` and leased to the caller, on failure it is `Empty` again. The context must be
    /// current.
    ///
    /// # Errors
    /// A driver rejection of the graph, the node or the instantiation.
    pub(crate) fn build(
        &self,
        (index, module): (usize, &GeneratedModule),
        node: &KernelNodeParams,
    ) -> Result<(), TensorError> {
        let slot = &self.slots[index];
        let (mut graph, mut kernel, mut exec) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );

        // SAFETY: initialized output slots; `node` is a valid parameter block whose function
        // and parameter pointers are live for these calls (the driver copies them); the
        // graph is destroyed on every error path and the executable owns a copy of it.
        let built = unsafe {
            check(ffi::cuGraphCreate(&mut graph, 0), "create graph").and_then(|()| {
                check(
                    ffi::cuGraphAddKernelNode_v2(&mut kernel, graph, std::ptr::null(), 0, node),
                    "add graph kernel node",
                )
                .and_then(|()| {
                    check(
                        ffi::cuGraphInstantiateWithFlags(&mut exec, graph, 0),
                        "instantiate graph",
                    )
                })
                .inspect_err(|_| {
                    let _ = ffi::cuGraphDestroy(graph);
                })
            })
        };

        if let Err(error) = built {
            self.ended(index);
            slot.state.store(EMPTY, Ordering::Release);
            return Err(error);
        }

        slot.graph.store(graph as usize, Ordering::Relaxed);
        slot.exec.store(exec as usize, Ordering::Relaxed);
        slot.node.store(kernel as usize, Ordering::Relaxed);
        slot.function
            .store(node.function as usize, Ordering::Relaxed);
        slot.doomed.store(false, Ordering::Relaxed);
        slot.module.store(module.id(), Ordering::Relaxed);

        if let Some(probe) = module.probe() {
            probe.graph_builds.fetch_add(1, Ordering::Relaxed);
        }

        // Release publishes the relaxed handle stores above to the next claimer.
        slot.state.store(BUSY, Ordering::Release);
        Ok(())
    }

    /// Points a `Reused` instance at the new addresses and extent. Affects only launches
    /// enqueued afterwards, which is why a slot is reused only after its flight retired.
    ///
    /// # Errors
    /// A driver rejection; the caller destroys the instance.
    pub(crate) fn rebind(&self, index: usize, node: &KernelNodeParams) -> Result<(), TensorError> {
        let slot = &self.slots[index];
        // SAFETY: the caller owns this built slot, so its executable and node are live and
        // unused by the stream; `node` is valid for the call and copied by the driver.
        check(
            unsafe {
                ffi::cuGraphExecKernelNodeSetParams_v2(
                    slot.exec.load(Ordering::Relaxed) as Handle,
                    slot.node.load(Ordering::Relaxed) as Handle,
                    node,
                )
            },
            "update graph kernel node",
        )
    }

    #[inline]
    pub(crate) fn executable(&self, index: usize) -> Handle {
        self.slots[index].exec.load(Ordering::Relaxed) as Handle
    }

    /// Marks an owned instance as unusable after the lease ends.
    pub(crate) fn doom(&self, index: usize) {
        self.slots[index].doomed.store(true, Ordering::Relaxed);
    }

    /// Destroys an owned (`Building` or `Busy`) instance and zeroes its identity. The
    /// context must be current. The caller publishes the next state.
    fn destroy_owned(&self, index: usize, probe: Option<&Arc<FusedProbe>>) {
        let slot = &self.slots[index];
        let (exec, graph) = (
            slot.exec.swap(0, Ordering::Relaxed),
            slot.graph.swap(0, Ordering::Relaxed),
        );

        if exec != 0 || graph != 0 {
            // SAFETY: the executable and graph were created by this pool, are owned by the
            // caller, and no launch of them is pending (it was fenced before the slot was
            // `Free`, and an owned slot is not launched concurrently). Release errors leave
            // nothing further to do.
            let status = unsafe {
                let status = ffi::cuGraphExecDestroy(exec as Handle);
                status | ffi::cuGraphDestroy(graph as Handle)
            };
            #[cfg(test)]
            if let (true, Some(probe)) = (status != 0, probe) {
                probe.inject.destroy_errors.fetch_add(1, Ordering::Relaxed);
            }

            #[cfg(not(test))]
            let _ = status;
            if let Some(probe) = probe {
                probe.graph_destroyed.fetch_add(1, Ordering::Relaxed);
            }
        }

        slot.node.store(0, Ordering::Relaxed);
        slot.function.store(0, Ordering::Relaxed);
        slot.doomed.store(false, Ordering::Relaxed);
        slot.module.store(0, Ordering::Release);
    }

    /// Destroys an owned `Busy` instance that was never launched (its rebind failed).
    pub(crate) fn discard(&self, index: usize, probe: Option<&Arc<FusedProbe>>) {
        self.destroy_owned(index, probe);
        self.ended(index);
        self.slots[index].state.store(EMPTY, Ordering::Release);
    }

    /// Ends a lease: the instance becomes reusable, or is destroyed if it was doomed.
    fn release(&self, index: usize, module: &GeneratedModule) {
        let slot = &self.slots[index];
        if slot.doomed.load(Ordering::Relaxed) {
            // If the context cannot be entered the handles are reclaimed with the context.
            if let Ok(_current) = module.context().enter() {
                self.destroy_owned(index, module.probe());
            }
            self.ended(index);
            slot.state.store(EMPTY, Ordering::Release);
        } else {
            self.free(index);
        }
    }

    /// Makes an owned instance reusable.
    fn free(&self, index: usize) {
        self.ended(index);
        self.slots[index].state.store(FREE, Ordering::Release);
    }

    /// Destroys every instance of `module`; runs before the module is unloaded, with the
    /// context current. No instance of the module can be `Busy`: a lease holds an `Arc` of the
    /// module, so the module is not dropping while one exists, and a lease releases its slot
    /// before dropping that `Arc`. A `Building` slot carrying the id is another thread
    /// evicting it; wait for that to finish so the unload cannot overtake the destroy.
    pub(crate) fn retire_module(&self, module: u64, probe: Option<&Arc<FusedProbe>>) {
        for (index, slot) in self.slots.iter().enumerate() {
            loop {
                match slot.state.load(Ordering::Acquire) {
                    EMPTY => break,
                    _ if slot.module.load(Ordering::Acquire) != module => break,
                    FREE => {
                        if slot.claim(FREE, BUILDING) {
                            self.destroy_owned(index, probe);
                            slot.state.store(EMPTY, Ordering::Release);
                            break;
                        }
                    }
                    BUILDING => std::thread::yield_now(),
                    _ => {
                        debug_assert!(false, "a busy instance outlived its module");
                        break;
                    }
                }
            }
        }
    }

    /// Destroys whatever is left; the context is being torn down and nothing else runs.
    pub(crate) fn destroy_all(&self) {
        for index in 0..INSTANCES {
            self.destroy_owned(index, None);
            self.slots[index].state.store(EMPTY, Ordering::Release);
        }
    }
}

/// Exclusive use of one instance by one in-flight invocation. Retained in the invocation's
/// flight, so it ends after the flight's event fence and, because it holds the module, the
/// module (and through it the context and the instance) cannot be torn down before then.
pub(crate) struct Lease {
    module: Arc<GeneratedModule>,
    index: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.module
            .context()
            .graphs
            .release(self.index, &self.module);
    }
}

/// Launches `function` with `parameters` through a pooled graph instance on `flight`'s
/// stream. `Ok(true)` means it was launched; `Ok(false)` means nothing was launched (pool
/// exhausted, or a build or rebind was rejected) and the caller launches ordinarily.
///
/// # Errors
/// The graph launch itself failed: terminal, the flight drains and the instance is destroyed
/// after it. Nothing is replayed.
pub(crate) fn launch(
    (module, flight): (&Arc<GeneratedModule>, &mut Flight),
    (function, grid, block): (usize, u32, u32),
    parameters: &mut [*mut c_void],
) -> Result<bool, TensorError> {
    let context: &Arc<Context> = module.context();
    let (pool, probe) = (&context.graphs, module.probe());
    let Ok(_current) = context.enter() else {
        return Ok(false);
    };

    let tally = |counter: fn(&FusedProbe) -> &AtomicUsize| {
        if let Some(probe) = probe {
            counter(probe).fetch_add(1, Ordering::Relaxed);
        }
    };

    let identity = (module.id(), function);
    let bind = |grid: u32| KernelNodeParams {
        function: function as Handle,
        grid: [grid, 1, 1],
        block: [block, 1, 1],
        shared_bytes: 0,
        kernel_params: parameters.as_ptr().cast_mut(),
        extra: std::ptr::null_mut(),
        kernel: std::ptr::null_mut(),
        context: std::ptr::null_mut(),
    };

    #[cfg(test)]
    let fault = |flag: fn(&crate::cuda::fused::probe::Inject) -> &AtomicBool| {
        probe.is_some_and(|probe| flag(&probe.inject).load(Ordering::SeqCst))
    };

    let (index, reused, prepared) = match pool.acquire(identity, probe) {
        Claim::Exhausted => {
            tally(|probe| &probe.graph_busy_ordinary);
            return Ok(false);
        }
        Claim::Reused(index) => {
            #[cfg(test)]
            let grid = if fault(|inject| &inject.bad_update) {
                0
            } else {
                grid
            };

            let prepared = pool.rebind(index, &bind(grid));
            if prepared.is_ok() {
                tally(|probe| &probe.graph_rebinds);
            }

            (index, true, prepared)
        }
        Claim::Vacant(index) => {
            #[cfg(test)]
            let grid = if fault(|inject| &inject.bad_build) {
                0
            } else {
                grid
            };

            (index, false, pool.build((index, module), &bind(grid)))
        }
    };

    if prepared.is_err() {
        // Nothing was launched through this instance. A rejected rebind leaves the
        // instance unusable (recaptured by the next acquire); a rejected build already
        // left its slot empty.
        if reused {
            pool.discard(index, probe);
        }
        tally(|probe| &probe.graph_fallbacks);
        return Ok(false);
    }

    flight.retain(Lease {
        module: Arc::clone(module),
        index,
    });

    let executable = pool.executable(index);
    #[cfg(test)]
    let executable = if fault(|inject| &inject.bad_graph_launch) {
        std::ptr::null_mut()
    } else {
        executable
    };

    // SAFETY: the executable is owned by this invocation's lease and bound to its operand
    // addresses; the stream belongs to the entered context; operands, module and instance
    // are retained by the flight until after its fence.
    let status = unsafe { ffi::cuGraphLaunch(executable, flight.stream()) };

    if status != 0 {
        pool.doom(index);
        return Err(crate::cuda::error(format!(
            "CUDA launch graph failed ({status})"
        )));
    }

    tally(|probe| &probe.graph_launches);
    Ok(true)
}

#[cfg(test)]
mod tests;
