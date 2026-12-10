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

/// Installs dtype, device, operation and kernel descriptors; [`build`](Self::build) freezes them.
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

/// Installs descriptors into a [`RuntimeBuilder`].
pub trait Provider {
    /// Registers this provider's descriptors, propagating installation failures.
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError>;

    /// True when installation requires library helper threads.
    ///
    /// The default is false. A provider that returns true is rejected when the
    /// client is caller-only or this build omits `parallel`.
    fn requires_library_helpers(&self) -> bool {
        false
    }
}

/// Built-in CPU dtypes, operations, and kernels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct BuiltinCpuProvider;

impl Runtime {
    /// Starts an empty catalog with default execution, memory and numerical policies.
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
    /// Default placement for constructors; ordinary runtimes use CPU.
    #[inline]
    #[must_use]
    pub fn default_device(mut self, device: DeviceInstance) -> Self {
        self.default_device = Some(device);
        self
    }

    /// The instance already registered for `identity`, so a provider installed after a device
    /// provider (a generator for that device) can name it without owning the registration.
    #[inline]
    pub fn registered_device(&self, identity: DeviceIdentity) -> Option<DeviceInstance> {
        self.devices
            .iter()
            .find(|device| device.identity() == identity)
            .copied()
    }

    /// Backend for this exact registered context; metadata-only entries have none.
    #[inline]
    pub fn device_backend(&self, device: DeviceInstance) -> Option<&Arc<dyn Device>> {
        let index = device.index() as usize;
        self.devices.get(index).filter(|known| **known == device)?;
        self.device_backends[index].as_ref()
    }

    /// Enables automatic interpreted elementwise fusion (default: enabled).
    #[inline]
    #[must_use]
    pub fn fusion(mut self, enabled: bool) -> Self {
        self.fusion = enabled;
        self
    }

    /// Enables bounded dispatch tracing. Zero (the default) disables recording.
    #[inline]
    #[must_use]
    pub fn dispatch_trace_limit(mut self, entries: usize) -> Self {
        self.dispatch_trace_limit = entries;
        self
    }

    /// Restrict detected x86 features. Never enables instructions the host lacks.
    ///
    /// AVX-512 is opt-in for 0.4. Include `avx512f` here on a supporting host.
    /// Default promotion requires its deferred suite to execute on AVX-512 hardware
    /// or under an external instruction emulator (correctness only, never timing).
    #[inline]
    #[must_use]
    pub fn cpu_features(mut self, features: CpuFeatures) -> Self {
        self.cpu_features = Some(features);
        self
    }

    /// Checked worker limits, affinity, and optional CPU subset.
    #[inline]
    #[must_use]
    pub fn cpu_execution(mut self, options: CpuExecutionOptions) -> Self {
        self.cpu_execution = options;
        self
    }

    /// Attach a sendable executor so a new owner can share persistent workers.
    #[inline]
    #[must_use]
    pub fn cpu_executor(mut self, executor: Arc<CpuExecutor>) -> Self {
        self.cpu_executor = Some(executor);
        self
    }

    /// Replaces the default unbounded backing and 64 MiB ready-cache budget.
    #[inline]
    #[must_use]
    pub fn memory_policy(mut self, policy: MemoryPolicy) -> Self {
        self.memory_policy = policy;
        self
    }

    /// Selects host backing; ordinary Rust allocation remains the default.
    /// Unsupported VM targets fail at `build`; acquisition failures do not fall back.
    #[inline]
    #[must_use]
    pub fn host_allocator(mut self, kind: HostAllocatorKind) -> Self {
        self.host_allocator = kind;
        self
    }

    /// Replaces the default [`TuningPolicy`]. `build` rejects an inconsistent policy.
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

    /// Installs a provider, rejecting helper requirements forbidden by this client or build.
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

    /// Registers an independently owned backend for a distinct device context.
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

    /// Registers an existing backend owner, also usable by its kernel installers.
    pub fn register_shared_device_backend(
        &mut self,
        identity: DeviceIdentity,
        backend: Arc<dyn Device>,
    ) -> Result<DeviceInstance, TensorError> {
        let instance = self.register_device(identity)?;
        self.device_backends[instance.index() as usize] = Some(backend);
        Ok(instance)
    }

    /// Registers a dtype, rejecting duplicate identities or exhausted catalog indices.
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
    /// Returns the prospective instance, valid for registration while the device
    /// list is unchanged. It is not an installed device until registration succeeds.
    ///
    /// # Errors
    /// Invalid or duplicate identity, or exhausted device indices.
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

    /// Registers a checked device identity, supplying host backing for host memory domains.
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

    /// Validates and freezes the catalog, registers its CPU client and creates a runtime owner.
    pub fn build(mut self) -> Result<Runtime, TensorError> {
        let host_allocator = self.validate()?;
        let tuning = self.tuning_state();
        self.validate_tables()?;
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
