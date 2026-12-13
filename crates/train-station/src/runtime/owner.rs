//! Owner-local runtime over a frozen dtype/device catalog and shared pool.

use std::cell::{Cell, Ref, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{CatalogDtypeId, Dtype};
use crate::error::{ErrorKind, TensorError};
use crate::execution::SelectionMemo;
use crate::kernel::{DispatchMode, SelectedPath};
use crate::memory::{MemoryPolicy, MemoryStats, Pool, PoolDiagnostics, packed::PackedCache};
use crate::operation::Numerics;
use crate::plan::PlanCache;
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, Catalog, CatalogDeviceId, ClientId, CpuExecutionOptions,
    CpuExecutor, CpuFeatures, DeviceInstance, HardwareProfile, HardwareSnapshot, MemoryDomain,
    ProviderIdentity, Submission, TuningPolicy, TuningState, catalog::ClientRegistration,
    deferral::DeferralState, executor::in_cpu_worker,
};

thread_local! {
    static CURRENT: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

/// Default plan-cache limit: entries and rounded bytes.
pub(super) const DEFAULT_PLAN_CACHE_LIMIT: (usize, usize) = (256, 8 * 1024 * 1024);
/// Default packed-cache limit: entries and rounded bytes.
pub(super) const DEFAULT_PACKED_CACHE_LIMIT: (usize, usize) = (64, 32 * 1024 * 1024);

pub(super) struct RuntimeInner {
    pub(super) catalog: Arc<Catalog>,
    pub(super) pool: Arc<Pool>,
    pub(super) air_brake: Cell<bool>,
    pub(super) fusion_planning: Cell<bool>,
    pub(super) deferral: Rc<DeferralState>,
    pub(super) deferral_diagnostics: Cell<crate::runtime::DeferralDiagnostics>,
    pub(crate) plan_cache: RefCell<PlanCache>,
    pub(super) selection_memo: SelectionMemo,
    pub(super) packed_cache: RefCell<PackedCache>,
    pub(super) next_leaf: Cell<u64>,
    pub(super) selected_paths: RefCell<Vec<SelectedPath>>,
    pub(super) dispatch_trace_limit: Cell<usize>,
    pub(super) dispatch_trace_truncated: Cell<bool>,
    pub(super) registration: Rc<ClientRegistration>,
    pub(super) tuning: TuningState,
    pub(super) submissions: RefCell<VecDeque<Submission>>,
    pub(super) submission_launches: Cell<usize>,
}

impl RuntimeInner {
    /// Fresh owner state: both flags off, empty queues and trace, leaf counter zero.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        catalog: Arc<Catalog>,
        pool: Arc<Pool>,
        plan_cache: PlanCache,
        packed_cache: PackedCache,
        dispatch_trace_limit: usize,
        registration: Rc<ClientRegistration>,
        tuning: TuningState,
        deferral: Rc<DeferralState>,
    ) -> Self {
        // Forks share a protected registration; only new registrations need protection.
        if Rc::strong_count(&registration) == 1 {
            registration
                .executor
                .protect_runtime_client(registration.client, catalog.requires_library_helpers);
        }

        Self {
            catalog,
            pool,
            air_brake: Cell::new(false),
            fusion_planning: Cell::new(false),
            deferral,
            deferral_diagnostics: Cell::default(),
            plan_cache: RefCell::new(plan_cache),
            selection_memo: SelectionMemo::new(),
            packed_cache: RefCell::new(packed_cache),
            submissions: RefCell::new(VecDeque::new()),
            submission_launches: Cell::new(0),
            next_leaf: Cell::new(0),
            selected_paths: RefCell::new(Vec::new()),
            dispatch_trace_limit: Cell::new(dispatch_trace_limit),
            dispatch_trace_truncated: Cell::new(false),
            registration,
            tuning,
        }
    }
}

/// Owner-local execution domain over a frozen catalog and a shared pool; neither `Send` nor `Sync`.
///
/// # Application threads and budgets
///
/// | Scope | State |
/// |---|---|
/// | Thread | Current constructor owner selected by [`Self::enter`]; otherwise a lazily built default owner with its own catalog and pool |
/// | Owner | Graphs, plan/packed caches, tuning records, submission queue and diagnostics trace; cloning a Runtime shares this state |
/// | CPU client | Execution policy and registration; [`Self::fork`] shares it, [`Self::from_shared`] registers a new one |
/// | Shared resources | Immutable catalog, pool backing/cache limits and counters, and executor admission/workers |
///
/// Thread defaults share the process executor, with separate pools allowing
/// unbounded backing and 64 MiB ready retention, without eager allocation. Share
/// an explicit pool to bound aggregate backing across request threads. Metadata,
/// owner caches and application allocations remain outside that budget.
/// Each owner retains separate plan/packed caches, even with a shared pool.
///
/// Construct the local owner once per persistent request thread and enter it
/// around constructors and imports. Only the catalog and pool cross threads:
///
/// ```
/// use std::sync::Arc;
/// use train_station::{BuiltinCpuProvider, Runtime, Tensor};
/// use train_station::memory::MemoryPolicy;
/// use train_station::runtime::{CpuExecutionOptions, CpuThreading};
///
/// let options = CpuExecutionOptions::new()
///     .with_threading(CpuThreading::CallerOnly)
///     .with_max_workers(1);
/// let root = Runtime::builder()
///     .cpu_execution(options.clone())
///     .memory_policy(MemoryPolicy::bounded(16 << 20, 4 << 20)?)
///     .install(BuiltinCpuProvider)?
///     .build()?;
/// std::thread::scope(|scope| {
///     let mut requests = Vec::new();
///     for _ in 0..2 {
///         let catalog = Arc::clone(root.catalog());
///         let pool = Arc::clone(root.pool());
///         let options = options.clone();
///         requests.push(scope.spawn(move || {
///             let local = Runtime::from_shared(catalog, pool, options).unwrap();
///             local.enter(|| {
///                 let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
///                 assert_eq!(input.to_vec::<f32>().unwrap(), [1.0, 2.0]);
///             });
///         }));
///     }
///     for request in requests {
///         request.join().unwrap();
///     }
/// });
/// assert!(root.memory_stats().backing_charge() <= 16 << 20);
/// # Ok::<(), train_station::TensorError>(())
/// ```
///
/// `CallerOnly` forbids library helpers; a worker ceiling of one alone does not express that
/// permission. Client ceilings bound each invocation, not the aggregate of request threads.
/// `from_shared` always joins the process-default executor, even when the source owner uses a
/// dedicated executor. To choose an application-wide CPU ceiling or placement, supply one dedicated
/// [`CpuExecutor`] to each [`RuntimeBuilder::cpu_executor`](crate::RuntimeBuilder::cpu_executor);
/// those builds create independent pools. [`CpuExecutor::isolated`] additionally reserves capacity
/// or fails. Sharing a pool and a dedicated executor across threads is not exposed by
/// `from_shared`.
///
/// # Cross-thread values and gradients
///
/// A loader sends [`Tensor::transfer`](crate::Tensor::transfer) packets through a bounded channel;
/// the trainer calls [`Transfer::receive`](crate::Transfer::receive) inside its entered runtime.
/// Compatible host handoff copies no payload bytes and retains no gradient history. Drop the
/// received tensor, host reads and packet before acknowledging reuse. The final storage release
/// returns backing to its issuing pool if that pool still exists, otherwise frees it; receiving
/// does not reassign its charge. With the default 64 MiB ready-cache limit, a block above 64 MiB is
/// freed on return rather than retained. Budget the queue and all live consumers too. No latency or
/// loader-throughput guarantee is made for handoff.
///
/// [`Tensor::gradient_work`](crate::Tensor::gradient_work) returns sendable
/// [`GradientWork`](crate::gradtrack::GradientWork) and a local receipt. Workers enter compatible
/// runtimes, call [`GradientWork::run`](crate::gradtrack::GradientWork::run) and return
/// [`GradientBatch`](crate::gradtrack::GradientBatch) values. Keep receipts on the trainer; merge
/// batches in fixed order with
/// [`GradientMerge::backward_all`](crate::gradtrack::GradientMerge::backward_all). Divide the loss
/// explicitly for a mean. Runs fork the entered owner's pool/client with empty caches. Bound
/// concurrent batches and their saved/gradient storage.
pub struct Runtime {
    pub(super) inner: Rc<RuntimeInner>,
}

impl Runtime {
    /// Creates a thread-local owner over a catalog and pool shared with another runtime.
    ///
    /// Send clones of [`Self::catalog`] and [`Self::pool`] to the other thread. The new owner
    /// registers a client on the process-default executor under `options` and starts with
    /// empty caches, default cache limits and the default tuning policy. See [`Runtime`] for
    /// the recipe and the executor limitation.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if `options` is invalid, no client slot is free, the catalog has
    /// no host device, or the catalog requires library helpers that `options` forbids.
    pub fn from_shared(
        catalog: Arc<Catalog>,
        pool: Arc<Pool>,
        options: CpuExecutionOptions,
    ) -> Result<Self, TensorError> {
        if catalog.requires_library_helpers && !options.threading().permits_library_helpers() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "shared catalog requires library helpers that this client or build does not allow",
            ));
        }

        if !catalog
            .devices()
            .iter()
            .any(|device| device.memory_domain() == MemoryDomain::Host)
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "shared owner requires an installed host device",
            ));
        }

        let executor = CpuExecutor::process_default()?;
        let client = executor.register_client(options)?;
        let snapshot = executor.hardware();
        let preferred_numa = Cell::new(executor.preferred_numa(client, &snapshot));

        Ok(Self {
            inner: Rc::new(RuntimeInner::new(
                catalog,
                pool,
                PlanCache::new(DEFAULT_PLAN_CACHE_LIMIT),
                PackedCache::new(DEFAULT_PACKED_CACHE_LIMIT),
                0,
                Rc::new(ClientRegistration {
                    executor,
                    client,
                    hardware: RefCell::new(snapshot),
                    preferred_numa,
                }),
                TuningState::new(TuningPolicy::DEFAULT),
                Rc::new(DeferralState::new(crate::runtime::DeferralPolicy::default())),
            )),
        })
    }

    pub(crate) fn plan_fusion<T>(&self, body: impl FnOnce() -> T) -> Option<T> {
        if self.inner.fusion_planning.get() {
            return None;
        }
        Some(self.without_fusion(body))
    }

    pub(crate) fn without_fusion<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }

        let previous = self.inner.fusion_planning.replace(true);
        let _restore = Restore(&self.inner.fusion_planning, previous);

        body()
    }

    /// Selects this runtime for tensor constructors on the current thread.
    ///
    /// Return or unwind restores the prior owner, including in nested scopes.
    /// Existing and returned tensors retain their owners and remain usable outside.
    /// Operations mixing owners return an error, so create every operand of a call inside the
    /// same `enter`. [`Runtime::builder`] and [`RuntimeBuilder`](crate::RuntimeBuilder) show how
    /// to configure a runtime.
    pub fn enter<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Restore(Option<Runtime>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.with(|cell| {
                    cell.replace(self.0.take());
                });
            }
        }

        let previous = CURRENT.with(|cell| cell.replace(Some(Runtime::clone(self))));
        let _restore = Restore(previous);

        body()
    }

    /// Creates a same-thread owner that shares this catalog, pool and CPU client.
    ///
    /// The fork starts with empty caches at the parent's limits. Use [`Self::from_shared`]
    /// across threads. CPU policy changes apply to both owners, with the per-field
    /// visibility described on [`CpuExecutor::reconfigure_client`].
    pub fn fork(&self) -> Runtime {
        Runtime {
            inner: Rc::new(RuntimeInner::new(
                Arc::clone(self.catalog()),
                Arc::clone(self.pool()),
                self.inner.plan_cache.borrow().empty(),
                self.inner.packed_cache.borrow().empty(),
                self.inner.dispatch_trace_limit.get(),
                Rc::clone(&self.inner.registration),
                self.inner.tuning.fork(),
                Rc::clone(&self.inner.deferral),
            )),
        }
    }

    /// Frozen catalog of dtypes and devices this runtime uses.
    #[inline]
    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.inner.catalog
    }

    #[inline]
    pub(crate) fn selection_memo(&self) -> &SelectionMemo {
        &self.inner.selection_memo
    }

    /// Shared memory pool this owner allocates from.
    #[inline]
    pub fn pool(&self) -> &Arc<Pool> {
        &self.inner.pool
    }

    /// Backing bytes charged to the shared pool (not RSS); forks report the same pool.
    #[inline]
    pub fn memory_stats(&self) -> MemoryStats {
        self.inner.pool.memory_stats()
    }

    /// Replaces the pool's backing and ready-cache limits while work is live.
    ///
    /// Forks share the pool and see the change. Completed cached blocks above the new
    /// ceilings are retired immediately; pending cached backing stays charged until a later
    /// pool pass observes completion. Live leases, saves and submissions are never revoked.
    ///
    /// Returns the bytes still charged above the new backing limit, or zero when everything
    /// fits. While usage exceeds that limit, new reservations fail with
    /// [`ErrorKind::Allocation`] and dropped blocks are retired instead of cached. Raising
    /// limits only admits future work. The waste ceiling is fixed by [`MemoryPolicy`] and is
    /// not changed here; the retention mode is. Charges are not RSS.
    #[inline]
    pub fn set_memory_policy(&self, policy: MemoryPolicy) -> usize {
        self.inner.pool.set_policy(policy);
        self.inner
            .pool
            .memory_stats()
            .backing_charge()
            .saturating_sub(policy.backing_limit())
    }

    /// Cumulative pool event counts and high-water backing (not RSS; no byte traffic).
    #[inline]
    pub fn memory_diagnostics(&self) -> PoolDiagnostics {
        self.inner.pool.diagnostics()
    }

    /// Shared CPU executor this owner submits numeric work to.
    #[inline]
    pub fn cpu_executor(&self) -> &Arc<CpuExecutor> {
        &self.inner.registration.executor
    }

    /// This owner's client id on the CPU executor, shared by its forks.
    ///
    /// The registration cannot be removed explicitly; it is released when the last owner
    /// or fork is dropped.
    #[inline]
    pub fn cpu_client(&self) -> ClientId {
        self.inner.registration.client
    }

    /// Executor hardware snapshot for per-op kernel selection. Steady state
    /// loads only the topology epoch; see `ClientRegistration::hardware`.
    #[inline]
    pub(crate) fn cpu_hardware(&self) -> Ref<'_, HardwareSnapshot> {
        self.inner.registration.hardware()
    }

    /// Whether both handles refer to the same owner.
    #[inline]
    pub fn same_owner(&self, other: &Runtime) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether both runtimes share one catalog.
    #[inline]
    pub fn same_catalog(&self, other: &Runtime) -> bool {
        Arc::ptr_eq(&self.inner.catalog, &other.inner.catalog)
    }

    /// Whether both runtimes share one pool.
    #[inline]
    pub fn same_pool(&self, other: &Runtime) -> bool {
        Arc::ptr_eq(&self.inner.pool, &other.inner.pool)
    }

    /// Dtype registered under `id`; `None` for an id from another catalog.
    #[inline]
    pub fn dtype(&self, id: CatalogDtypeId) -> Option<&Dtype> {
        self.inner.catalog.dtype(id)
    }

    /// Device registered under `id`; `None` for an id from another catalog.
    #[inline]
    pub fn device(&self, id: CatalogDeviceId) -> Option<&DeviceInstance> {
        self.inner.catalog.device(id)
    }

    /// The built-in host CPU device, or `None` if the catalog does not install it.
    #[inline]
    pub fn cpu_device(&self) -> Option<&DeviceInstance> {
        self.inner.catalog.lookup_device(CPU_DEVICE)
    }

    /// Whether a reverse-mode pass on this owner currently holds the air brake.
    #[inline]
    pub(crate) fn air_brake_held(&self) -> bool {
        self.inner.air_brake.get()
    }

    /// Engages or releases the air brake that rejects nested reverse-mode passes on this owner.
    #[inline]
    pub(crate) fn set_air_brake(&self, held: bool) {
        self.inner.air_brake.set(held);
    }

    #[inline]
    pub(crate) fn next_leaf_raw(&self) -> u64 {
        let id = self.inner.next_leaf.get();
        self.inner.next_leaf.set(id + 1);
        id
    }

    /// Kernel dispatch mode frozen into the catalog.
    #[inline]
    pub fn dispatch_mode(&self) -> &DispatchMode {
        self.inner.catalog.dispatch_mode()
    }

    /// Numerics policy frozen into the catalog.
    #[inline]
    pub fn numerics(&self) -> Numerics {
        self.inner.catalog.numerics()
    }

    /// CPU SIMD features used for kernel selection: the host's features intersected with those
    /// requested at build time.
    #[inline]
    pub fn cpu_features(&self) -> CpuFeatures {
        self.inner.catalog.cpu_features()
    }

    /// Device that tensor constructors place data on, chosen when the catalog was built (the CPU by
    /// default).
    #[inline]
    pub fn default_device(&self) -> Option<&DeviceInstance> {
        self.catalog().default_device.as_ref()
    }
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }
}

/// Returns the runtime that tensor constructors use on this thread.
///
/// This is the runtime selected by [`Runtime::enter`], or otherwise a built-in CPU runtime
/// created on first use and kept for the thread's lifetime.
///
/// # Errors
///
/// - [`ErrorKind::Execution`] when called from a CPU executor worker thread.
/// - Any error from building the default runtime (see
///   [`RuntimeBuilder::build`](crate::RuntimeBuilder::build)).
pub fn default_runtime() -> Result<Runtime, TensorError> {
    if in_cpu_worker() {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "cpu workers cannot create an owner domain",
        ));
    }

    CURRENT.with(|cell| {
        if let Some(runtime) = cell.borrow().as_ref() {
            return Ok(Runtime::clone(runtime));
        }

        let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
        *cell.borrow_mut() = Some(Runtime::clone(&runtime));
        Ok(runtime)
    })
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<CatalogDtypeId>();
const _: () = assert_send_sync::<BuiltinCpuProvider>();
const _: () = assert_send_sync::<ProviderIdentity>();
const _: () = assert_send_sync::<CpuExecutor>();
const _: () = assert_send_sync::<HardwareProfile>();
const _: () = assert_send_sync::<CpuExecutionOptions>();
