//! Runtime construction: the builder, provider installation and checked policy.

use std::cell::{Cell, RefCell};
use std::mem;
use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{CatalogDtypeId, CatalogToken, Dtype};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{DispatchMode, KernelDescriptor, KernelFeature, freeze_kernels};
use crate::memory::packed::PackedCache;
use crate::memory::vm::HostAllocator;
use crate::memory::{HostAllocatorKind, MemoryPolicy, Pool};
use crate::operation::{
    CastRule, Numerics, OperationDescriptor, PromotionRule, dense_tables, validate_promotions,
};
use crate::ops::shared::simd::disable_absent_isa;
use crate::plan::{
    DependencyTable, GeneratorDescriptor, GradientSupport, LoweringDescriptor, PlanCache,
    validate_dependencies,
};

use crate::runtime::catalog::ClientRegistration;
use crate::runtime::owner::{DEFAULT_PACKED_CACHE_LIMIT, DEFAULT_PLAN_CACHE_LIMIT};
#[cfg(test)]
use crate::runtime::tuning::Clock;
use crate::runtime::tuning::TuningPolicy;
use crate::runtime::{
    CPU_DEVICE, Catalog, CatalogRevision, CpuDevice, CpuExecutionOptions, CpuExecutor, CpuFeatures,
    Device, DeviceIdentity, DeviceInstance, MemoryDomain, ProviderIdentity, Runtime, RuntimeInner,
    TuningState,
};

/// Collects dtype, device, operation and kernel descriptors and policies for a [`Runtime`].
///
/// Create one with [`Runtime::builder`], install providers and set policies, then call
/// [`build`](Self::build) to freeze the catalog and create the runtime.
///
/// # Examples
///
/// ```
/// use train_station::{BuiltinCpuProvider, CpuExecutionOptions, CpuThreading, Runtime, Tensor};
///
/// let runtime = Runtime::builder()
///     .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
///     .install(BuiltinCpuProvider)?
///     .build()?;
/// let tensor = runtime.enter(|| Tensor::from_slice(&[1.0_f32, 2.0]))?;
/// assert_eq!(tensor.to_vec::<f32>()?, [1.0, 2.0]);
/// # Ok::<(), train_station::TensorError>(())
/// ```
#[derive(Debug)]
pub struct RuntimeBuilder {
    pub(crate) token: CatalogToken,
    pub(super) dtypes: Vec<Dtype>,
    pub(super) devices: Vec<DeviceInstance>,
    pub(super) default_device: Option<DeviceInstance>,
    pub(super) device_backends: Vec<Option<Arc<dyn Device>>>,
    pub(crate) operations: Vec<OperationDescriptor>,
    pub(crate) kernels: Vec<KernelDescriptor>,
    pub(crate) providers: Vec<ProviderIdentity>,
    pub(crate) dispatch_mode: DispatchMode,
    pub(crate) numerics: Numerics,
    pub(super) dispatch_trace_limit: usize,
    pub(crate) plan_cache_limit: (usize, usize),
    pub(crate) packed_cache_limit: (usize, usize),
    pub(crate) disabled_features: Vec<KernelFeature>,
    pub(crate) promotions: Vec<PromotionRule>,
    pub(crate) casts: Vec<CastRule>,
    pub(super) cpu_features: Option<CpuFeatures>,
    pub(super) cpu_execution: CpuExecutionOptions,
    pub(super) cpu_executor: Option<Arc<CpuExecutor>>,
    pub(super) memory_policy: MemoryPolicy,
    pub(super) deferral_policy: crate::runtime::DeferralPolicy,
    pub(super) host_allocator: HostAllocatorKind,
    pub(crate) fusion: bool,
    pub(crate) lowerings: Vec<LoweringDescriptor>,
    pub(crate) generators: Vec<GeneratorDescriptor>,
    pub(crate) selective_gradients: Option<GradientSupport>,
    pub(crate) dependencies: DependencyTable,
    pub(crate) builtin_complete: bool,
    pub(crate) builtin_operation_count: usize,
    pub(crate) builtin_operation_start: usize,
    pub(super) tuning: TuningPolicy,
    pub(super) requires_library_helpers: bool,
    #[cfg(test)]
    pub(super) tuning_clock: Option<Clock>,
}

/// A source of descriptors that [`RuntimeBuilder::install`] adds to the catalog.
pub trait Provider {
    /// Registers this provider's descriptors with `builder`.
    ///
    /// # Errors
    ///
    /// Returns the installation failure, typically [`ErrorKind::Catalog`].
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError>;

    /// Whether this provider needs library helper threads.
    ///
    /// Defaults to `false`. [`RuntimeBuilder::install`] rejects a provider that returns `true`
    /// when the CPU client is caller-only or the build omits the `parallel` feature.
    fn requires_library_helpers(&self) -> bool {
        false
    }
}

/// Provider of the built-in CPU dtypes, operations and kernels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct BuiltinCpuProvider;

impl Runtime {
    /// Starts a builder with an empty catalog and default execution, memory and numerical
    /// policies.
    ///
    /// Install at least one provider, normally [`BuiltinCpuProvider`] for the CPU dtypes,
    /// device and operations, before [`RuntimeBuilder::build`]: `build` refuses a catalog
    /// with nothing installed. Without a builder, tensor constructors use
    /// [`default_runtime`](crate::default_runtime), a [`BuiltinCpuProvider`] runtime with
    /// default policies.
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder {
            token: CatalogToken::next(),
            dtypes: Vec::new(),
            devices: Vec::new(),
            device_backends: Vec::new(),
            default_device: None,
            operations: Vec::new(),
            kernels: Vec::new(),
            providers: Vec::new(),
            dispatch_mode: DispatchMode::automatic(),
            numerics: Numerics::STRICT,
            dispatch_trace_limit: 0,
            plan_cache_limit: DEFAULT_PLAN_CACHE_LIMIT,
            packed_cache_limit: DEFAULT_PACKED_CACHE_LIMIT,
            disabled_features: Vec::new(),
            promotions: Vec::new(),
            casts: Vec::new(),
            cpu_features: None,
            cpu_execution: CpuExecutionOptions::DEFAULT,
            cpu_executor: None,
            memory_policy: MemoryPolicy::DEFAULT,
            deferral_policy: crate::runtime::DeferralPolicy::default(),
            host_allocator: HostAllocatorKind::Global,
            fusion: true,
            lowerings: Vec::new(),
            generators: Vec::new(),
            selective_gradients: None,
            dependencies: DependencyTable::new(),
            builtin_complete: false,
            builtin_operation_count: 0,
            builtin_operation_start: usize::MAX,
            tuning: TuningPolicy::DEFAULT,
            requires_library_helpers: false,
            #[cfg(test)]
            tuning_clock: None,
        }
    }
}

impl RuntimeBuilder {
    /// Sets the device that tensor constructors place data on (the CPU when unset).
    #[inline]
    #[must_use]
    pub fn default_device(mut self, device: DeviceInstance) -> Self {
        self.default_device = Some(device);
        self
    }

    /// The device instance already registered for `identity`, or `None`.
    ///
    /// Lets a provider installed after a device provider (for example a generator for that
    /// device) refer to the device without owning its registration.
    #[inline]
    pub fn registered_device(&self, identity: DeviceIdentity) -> Option<DeviceInstance> {
        self.devices
            .iter()
            .find(|device| device.identity() == identity)
            .copied()
    }

    /// Backend registered for exactly this device instance, or `None` for a stale instance or a
    /// metadata-only device.
    #[inline]
    pub fn device_backend(&self, device: DeviceInstance) -> Option<&Arc<dyn Device>> {
        let index = device.index() as usize;
        self.devices.get(index).filter(|known| **known == device)?;
        self.device_backends[index].as_ref()
    }

    /// Enables or disables automatic fusion of elementwise operations (enabled by default).
    #[inline]
    #[must_use]
    pub fn fusion(mut self, enabled: bool) -> Self {
        self.fusion = enabled;
        self
    }

    /// Sets the maximum number of dispatch trace entries recorded; zero (the default) disables
    /// tracing.
    #[inline]
    #[must_use]
    pub fn dispatch_trace_limit(mut self, entries: usize) -> Self {
        self.dispatch_trace_limit = entries;
        self
    }

    /// Restricts the CPU SIMD features used for kernel selection.
    ///
    /// Never enables instructions the host lacks. AVX-512 is off by default; include `avx512f`
    /// in `features` to use it on a supporting host.
    #[inline]
    #[must_use]
    pub fn cpu_features(mut self, features: CpuFeatures) -> Self {
        self.cpu_features = Some(features);
        self
    }

    /// Sets the CPU client's worker limits, affinity and optional CPU subset.
    #[inline]
    #[must_use]
    pub fn cpu_execution(mut self, options: CpuExecutionOptions) -> Self {
        self.cpu_execution = options;
        self
    }

    /// Registers the runtime's CPU client on `executor`, sharing its persistent workers.
    #[inline]
    #[must_use]
    pub fn cpu_executor(mut self, executor: Arc<CpuExecutor>) -> Self {
        self.cpu_executor = Some(executor);
        self
    }

    /// Sets the pool's memory policy, replacing the default of unbounded backing and a 64 MiB ready
    /// cache.
    #[inline]
    #[must_use]
    pub fn memory_policy(mut self, policy: MemoryPolicy) -> Self {
        self.memory_policy = policy;
        self
    }

    /// Selects how host memory is obtained; the global Rust allocator is the default.
    ///
    /// An unsupported virtual-memory target fails at `build`, and a failed acquisition does
    /// not fall back to the global allocator.
    #[inline]
    #[must_use]
    pub fn host_allocator(mut self, kind: HostAllocatorKind) -> Self {
        self.host_allocator = kind;
        self
    }

    /// Replaces the default [`TuningPolicy`]; `build` rejects an inconsistent policy.
    #[inline]
    #[must_use]
    pub fn tuning(mut self, policy: TuningPolicy) -> Self {
        self.tuning = policy;
        self
    }

    /// Replaces the tuning clock so tests control measured time.
    #[cfg(test)]
    pub(crate) fn tuning_clock(mut self, clock: Clock) -> Self {
        self.tuning_clock = Some(clock);
        self
    }

    /// Installs a provider's descriptors into the catalog.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Catalog`] if the provider requires library helpers that the CPU client
    ///   or this build forbids.
    /// - Any error returned by [`Provider::install`].
    pub fn install(mut self, provider: impl Provider) -> Result<Self, TensorError> {
        let requires_helpers = provider.requires_library_helpers();
        if requires_helpers && !self.cpu_execution.threading().permits_library_helpers() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "provider requires library helpers that this client or build does not allow",
            ));
        }

        provider.install(&mut self)?;
        self.requires_library_helpers |= requires_helpers;
        Ok(self)
    }

    /// Registers a device together with an independently owned backend.
    ///
    /// # Errors
    ///
    /// See [`Self::validate_device_registration`].
    pub fn register_device_backend(
        &mut self,
        identity: DeviceIdentity,
        backend: impl Device,
    ) -> Result<DeviceInstance, TensorError> {
        self.register_shared_device_backend(identity, Arc::new(backend))
    }

    fn tuning_state(&self) -> TuningState {
        #[cfg(test)]
        if let Some(clock) = self.tuning_clock {
            return TuningState::with_clock(self.tuning, clock);
        }

        TuningState::new(self.tuning)
    }

    /// Registers a device with a shared backend that kernel installers can also hold.
    ///
    /// # Errors
    ///
    /// See [`Self::validate_device_registration`].
    pub fn register_shared_device_backend(
        &mut self,
        identity: DeviceIdentity,
        backend: Arc<dyn Device>,
    ) -> Result<DeviceInstance, TensorError> {
        let instance = self.register_device(identity)?;
        self.device_backends[instance.index() as usize] = Some(backend);
        Ok(instance)
    }

    /// Registers a dtype and returns its catalog id.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if the dtype identity is already registered or the dtype
    /// catalog is full.
    pub fn register_dtype(&mut self, dtype: Dtype) -> Result<CatalogDtypeId, TensorError> {
        if self
            .dtypes
            .iter()
            .any(|existing| existing.identity() == dtype.identity())
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "duplicate dtype identity",
            ));
        }

        let index = catalog_index(self.dtypes.len(), "dtype catalog overflowed")?;
        self.dtypes.push(dtype);
        Ok(CatalogDtypeId::new(self.token, index))
    }

    /// Checks a device registration without changing the builder.
    ///
    /// Returns the prospective instance, which is valid only while the device list is
    /// unchanged and is not installed until registration succeeds.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Device`] if the identity's name, version or context is empty.
    /// - [`ErrorKind::Catalog`] if the identity is already registered or the device catalog
    ///   is full.
    pub fn validate_device_registration(
        &self,
        identity: DeviceIdentity,
    ) -> Result<DeviceInstance, TensorError> {
        if identity.name.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "device name must be nonempty",
            ));
        }

        if identity.version.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "device version must be nonempty",
            ));
        }

        if identity.context.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "device context must be nonempty",
            ));
        }

        if self
            .devices
            .iter()
            .any(|device| device.identity() == identity)
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "duplicate device identity",
            ));
        }

        let index = catalog_index(self.devices.len(), "device catalog overflowed")?;
        Ok(DeviceInstance::new(identity, self.token, index))
    }

    /// Registers a device identity; host-memory devices get the built-in host backend.
    ///
    /// # Errors
    ///
    /// See [`Self::validate_device_registration`].
    pub fn register_device(
        &mut self,
        identity: DeviceIdentity,
    ) -> Result<DeviceInstance, TensorError> {
        let instance = self.validate_device_registration(identity)?;
        self.devices.push(instance);
        self.device_backends
            .push(if identity.memory_domain == MemoryDomain::Host {
                Some(Arc::new(CpuDevice))
            } else {
                None
            });

        Ok(instance)
    }

    /// Validates and freezes the catalog, registers the CPU client and creates the runtime.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Catalog`] if nothing was installed (call
    ///   `.install(BuiltinCpuProvider)` first), an installed provider needs library helpers that
    ///   the CPU client forbids, the tuning policy is inconsistent, the dependency, promotion,
    ///   cast or kernel tables are invalid, or the CPU client cannot be registered.
    /// - [`ErrorKind::Device`] if the default device is not an installed backend.
    /// - [`ErrorKind::Allocation`] if the requested host allocator is unsupported on this target.
    pub fn build(mut self) -> Result<Runtime, TensorError> {
        let host_allocator = self.validate()?;
        let tuning = self.tuning_state();
        self.validate_tables()?;
        self.validate_nonempty()?;
        let catalog = Arc::new(self.freeze_catalog(CpuFeatures::detect())?);
        let registration = register_client(self.cpu_executor, self.cpu_execution)?;

        Ok(Runtime {
            inner: Rc::new(RuntimeInner::new(
                catalog,
                Pool::from_allocator(self.memory_policy, host_allocator),
                PlanCache::new(self.plan_cache_limit),
                PackedCache::new(self.packed_cache_limit),
                self.dispatch_trace_limit,
                registration,
                tuning,
                Rc::new(crate::runtime::deferral::DeferralState::new(
                    self.deferral_policy,
                )),
            )),
        })
    }

    /// Rejects an installation the client, devices, host allocator or tuning policy cannot serve.
    fn validate(&self) -> Result<HostAllocator, TensorError> {
        if self.requires_library_helpers
            && !self.cpu_execution.threading().permits_library_helpers()
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "catalog requires library helpers that this client or build does not allow",
            ));
        }

        if let Some(device) = self.default_device
            && (self.devices.get(device.index() as usize) != Some(&device)
                || self.device_backends[device.index() as usize].is_none())
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "default device is not an installed backend",
            ));
        }

        let host_allocator = HostAllocator::new(self.host_allocator)?;
        self.tuning.validate()?;
        Ok(host_allocator)
    }

    /// Checks the dependency, promotion and cast tables before they are frozen.
    fn validate_tables(&self) -> Result<(), TensorError> {
        validate_dependencies(self)?;
        validate_promotions(&self.promotions, &self.casts, &self.dtypes)
    }

    /// Refuses a catalog with nothing installed, whose every tensor call would fail.
    fn validate_nonempty(&self) -> Result<(), TensorError> {
        let is_empty = self.dtypes.is_empty()
            && self.devices.is_empty()
            && self.operations.is_empty()
            && self.kernels.is_empty()
            && self.lowerings.is_empty()
            && self.generators.is_empty();
        if is_empty {
            return Err(TensorError::catalog(
                "runtime catalog is empty: no dtype or device is installed; \
                 call `.install(BuiltinCpuProvider)` before `.build()`",
            ));
        }

        Ok(())
    }

    /// Freezes the installed descriptors into the immutable catalog, leaving the runtime-wide
    /// settings (executor, memory and cache limits) in the builder.
    fn freeze_catalog(&mut self, host: CpuFeatures) -> Result<Catalog, TensorError> {
        let (promotion_table, cast_table) =
            dense_tables(&self.promotions, &self.casts, &self.dtypes);

        let (operations, kernels) = freeze_kernels(
            mem::take(&mut self.operations),
            mem::take(&mut self.kernels),
        )?;

        let operation_types = operations
            .iter()
            .map(|operation| (operation.operation_type(), operation.id().index()))
            .collect();

        let cpu_features = match self.cpu_features {
            Some(requested) => host.restrict(requested),
            None => host.with_avx512f(false),
        };

        let mut disabled_features = mem::take(&mut self.disabled_features);
        disable_absent_isa(&mut disabled_features, cpu_features);

        let revision =
            CatalogRevision::of(&kernels, (&self.generators, &self.lowerings), cpu_features);

        let default_device = self.default_device.or_else(|| {
            self.devices
                .iter()
                .find(|device| device.identity() == CPU_DEVICE)
                .copied()
        });
        let device_backends = mem::take(&mut self.device_backends);

        Ok(Catalog {
            requires_library_helpers: self.requires_library_helpers,
            token: self.token,
            dtypes: mem::take(&mut self.dtypes).into_boxed_slice(),
            devices: mem::take(&mut self.devices).into_boxed_slice(),
            device_dependencies: device_backends
                .iter()
                .map(|backend| {
                    backend
                        .as_ref()
                        .is_some_and(|backend| backend.supports_dependencies())
                })
                .collect(),
            device_backends: device_backends.into_boxed_slice(),
            default_device,
            operation_types,
            operations,
            kernels,
            promotion_table,
            cast_table,
            dispatch_mode: self.dispatch_mode.clone(),
            numerics: self.numerics,
            disabled_features: disabled_features.into_boxed_slice(),
            cpu_features,
            fusion: self.fusion,
            lowerings: mem::take(&mut self.lowerings).into_boxed_slice(),
            generators: mem::take(&mut self.generators).into_boxed_slice(),
            gradient_support: self.selective_gradients.unwrap_or_default(),
            revision,
        })
    }

    /// Injects hardware facts for metadata-only selector tests; never executes a kernel.
    #[cfg(test)]
    pub(crate) fn catalog_for_host(&mut self, host: CpuFeatures) -> Result<Catalog, TensorError> {
        self.freeze_catalog(host)
    }
}

/// Registers a client with its executor; explicit pinning gets a dedicated executor.
fn register_client(
    executor: Option<Arc<CpuExecutor>>,
    options: CpuExecutionOptions,
) -> Result<Rc<ClientRegistration>, TensorError> {
    let executor = match executor {
        Some(executor) => executor,
        None if options.affinity() != crate::runtime::AffinityPolicy::Unpinned => {
            Arc::new(CpuExecutor::try_new(options.clone())?)
        }
        None => CpuExecutor::process_default()?,
    };

    let client = executor.register_client(options)?;
    let snapshot = executor.hardware();
    let preferred_numa = Cell::new(executor.preferred_numa(client, &snapshot));
    let hardware = RefCell::new(snapshot);

    Ok(Rc::new(ClientRegistration {
        executor,
        client,
        hardware,
        preferred_numa,
    }))
}

pub(crate) fn catalog_index(len: usize, overflow: &'static str) -> Result<u32, TensorError> {
    u32::try_from(len).map_err(|_| TensorError::new(ErrorKind::Catalog, overflow))
}
