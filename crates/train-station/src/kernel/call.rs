//! Borrowed input and output views and the per-call context a kernel receives.

use std::fmt;
use std::sync::Arc;

use crate::error::TensorError;
use crate::layout::Layout;
use crate::memory::Pool;
use crate::operation::{Numerics, TensorSpec};
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, ClientId, CpuExecutor, CpuFeatures, DeviceInstance,
    TeamGrant,
};

#[cfg(doc)]
use crate::kernel::Kernel;
use crate::kernel::KernelConfiguration;

/// Initialized input borrow for a kernel. Not a tensor handle.
#[derive(Clone, Copy, Debug)]
pub struct KernelInput<'a> {
    spec: TensorSpec<&'a Layout>,
    ptr: *const u8,
    capacity: usize,
}

/// Fresh uninitialized storage or a read-only declared input alias.
#[derive(Debug)]
pub struct KernelOutput<'a> {
    alias: Option<usize>,
    spec: TensorSpec<&'a Layout>,
    ptr: *mut u8,
    capacity: usize,
}

/// Validated input and output borrows for [`Kernel::run`].
///
/// # Address bindings and future native objects
///
/// In v0.4 each operand binds an allocation base address and capacity; its layout
/// supplies the tensor byte offset and strides. CPU kernels use host pointers;
/// CUDA kernels form device addresses from these bindings. Neither operand
/// carries a provider-native resource object. See [`crate::runtime::DeviceMemory`]
/// for the trigger and acceptance requirements for an object-only backend.
///
/// That extension must borrow the native object from its original owner for this
/// invocation, validate the exact context owner before submission or access, and
/// compose the suballocation offset with the layout offset exactly once. Every
/// accessed byte must fit the available span and satisfy the consumer's alignment.
/// Inputs and declared output aliases remain read-only; only fresh outputs grant
/// write access. A binding or mapping cannot upgrade an alias to mutable access.
///
/// Synchronous work must join all readers and writers before the borrow ends.
/// Work outliving the call must retain the original storage lease, issuing
/// context, native resource, code, scratch and dependencies through last access,
/// including failure. Output readiness or cancellation alone does not retire a
/// remaining reader. The borrowed invocation must never be stored in an executable.
pub struct KernelCall<'a> {
    inputs: &'a [KernelInput<'a>],
    outputs: &'a mut [KernelOutput<'a>],
    numerics: Numerics,
    cpu_features: CpuFeatures,
    executor: Option<&'a CpuExecutor>,
    grant: Option<&'a TeamGrant<'a>>,
    client: Option<ClientId>,
    configuration: Option<KernelConfiguration>,
    pool: Option<&'a Arc<Pool>>,
    device: Option<DeviceInstance>,
    dependencies: &'a [crate::Submission],
}

impl fmt::Debug for KernelCall<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KernelCall")
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("numerics", &self.numerics)
            .field("client", &self.client)
            .field("configuration", &self.configuration)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl<'a> KernelInput<'a> {
    /// Builds an initialized input borrow.
    ///
    /// # Safety
    ///
    /// `ptr` must address an allocation of `capacity` bytes that outlives `'a` and
    /// cover `spec`'s layout span for the declared dtype. For a dependency-capable device call, initialization is established only
    /// after every `KernelCall::dependencies` predecessor succeeds. Otherwise
    /// only reachable scalar locations are initialized; spare capacity and padding need not be readable.
    #[inline]
    pub const unsafe fn new(spec: TensorSpec<&'a Layout>, ptr: *const u8, capacity: usize) -> Self {
        Self {
            spec,
            ptr,
            capacity,
        }
    }

    /// Bound dtype, device and layout metadata for this input.
    #[inline]
    pub const fn spec(&self) -> TensorSpec<&'a Layout> {
        self.spec
    }

    /// Allocation base address; the layout supplies the tensor's byte offset.
    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Available backing bytes, including any uninitialized holes or padding.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }
}

impl<'a> KernelOutput<'a> {
    /// Builds an exclusive uninitialized output borrow.
    ///
    /// # Safety
    ///
    /// `ptr` must address `capacity` exclusively owned bytes that outlive `'a`
    /// and cover `spec`'s layout span. Bytes may be uninitialized. The kernel
    /// must not form a safe slice of `T` until those bytes are initialized.
    #[inline]
    pub const unsafe fn new(spec: TensorSpec<&'a Layout>, ptr: *mut u8, capacity: usize) -> Self {
        Self {
            alias: None,
            spec,
            ptr,
            capacity,
        }
    }

    /// Binds a private uninitialized region for one joined source operation.
    ///
    /// # Safety
    /// The checked output span fits this placement. The caller follows the
    /// frame's schedule, including nonoverlap and initialization obligations.
    /// No kernel may retain the binding beyond the joined call.
    #[inline]
    pub(crate) unsafe fn scratch(
        spec: TensorSpec<&'a Layout>,
        frame: &'a crate::memory::RipTrack<'_>,
        index: usize,
    ) -> Option<Self> {
        // SAFETY: caller supplies the complete schedule/access proof.
        let (pointer, capacity) = unsafe { frame.region(index) }?;
        // SAFETY: this borrow is bounded by both frame and checked specification.
        Some(unsafe { Self::new(spec, pointer, capacity) })
    }

    pub(crate) fn alias(input: KernelInput<'a>, index: usize) -> Self {
        Self {
            alias: Some(index),
            spec: input.spec,
            ptr: input.ptr.cast_mut(),
            capacity: input.capacity,
        }
    }

    /// Bound dtype, device and layout metadata for this output.
    #[inline]
    pub const fn spec(&self) -> TensorSpec<&'a Layout> {
        self.spec
    }

    /// Raw output pointer. Not a safe mutable slice of initialized values.
    ///
    /// # Panics
    ///
    /// Panics when this output aliases an input; aliased outputs are read-only.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        assert!(self.alias.is_none(), "aliased outputs are read-only");
        self.ptr
    }

    /// Available backing bytes; capacity alone does not establish initialization.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Aliased outputs have no write capability. Kernels skip their initialization.
    #[inline]
    pub const fn alias_input(&self) -> Option<usize> {
        self.alias
    }
}

impl<'a> KernelCall<'a> {
    #[inline]
    pub(crate) const fn new(
        inputs: &'a [KernelInput<'a>],
        outputs: &'a mut [KernelOutput<'a>],
        numerics: Numerics,
    ) -> Self {
        Self {
            inputs,
            outputs,
            numerics,
            cpu_features: CpuFeatures::NONE,
            executor: None,
            grant: None,
            client: None,
            configuration: None,
            pool: None,
            device: None,
            dependencies: &[],
        }
    }

    /// Effective hardware-intersected features of the runtime owning this call.
    #[inline]
    pub const fn cpu_features(&self) -> CpuFeatures {
        self.cpu_features
    }

    #[inline]
    pub(crate) const fn with_cpu_features(mut self, features: CpuFeatures) -> Self {
        self.cpu_features = features;
        self
    }

    /// Attaches the executor used for this call's admitted CPU work.
    #[inline]
    pub const fn on_executor(mut self, executor: &'a CpuExecutor) -> Self {
        self.executor = Some(executor);
        self
    }

    /// Attaches the live team grant used to partition joined CPU work.
    #[inline]
    pub const fn with_grant(mut self, grant: &'a TeamGrant<'a>) -> Self {
        self.grant = Some(grant);
        self
    }

    /// Associates CPU admission with this registered client.
    #[inline]
    pub const fn for_client(mut self, client: ClientId) -> Self {
        self.client = Some(client);
        self
    }

    /// Attaches the complete schedule selected and bound for this invocation.
    #[inline]
    pub const fn with_configuration(mut self, configuration: KernelConfiguration) -> Self {
        self.configuration = Some(configuration);
        self
    }

    /// Attaches the pool available for invocation scratch and packing.
    #[inline]
    pub const fn with_pool(mut self, pool: &'a Arc<Pool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Attaches the selected device instance for this invocation.
    #[inline]
    pub const fn with_device(mut self, device: DeviceInstance) -> Self {
        self.device = Some(device);
        self
    }

    /// Input borrows in operation order; pending inputs require dependency completion.
    #[inline]
    pub const fn inputs(&self) -> &[KernelInput<'a>] {
        self.inputs
    }

    /// The input borrows for the whole call, so a kernel can hold them while it also
    /// borrows [`Self::outputs`].
    #[inline]
    pub(crate) const fn bound_inputs(&self) -> &'a [KernelInput<'a>] {
        self.inputs
    }

    /// Output borrows; declared aliases remain read-only.
    #[inline]
    pub fn outputs(&mut self) -> &mut [KernelOutput<'a>] {
        self.outputs
    }

    /// Numerical permissions captured for this invocation.
    #[inline]
    pub const fn numerics(&self) -> Numerics {
        self.numerics
    }

    /// Executor attached to this call, if CPU execution uses one.
    #[inline]
    pub const fn executor(&self) -> Option<&'a CpuExecutor> {
        self.executor
    }

    /// Live team grant attached to owner-side execution, if present.
    #[inline]
    pub const fn grant(&self) -> Option<&'a TeamGrant<'a>> {
        self.grant
    }

    /// Registered CPU client whose admission policy applies to this call.
    #[inline]
    pub const fn client(&self) -> Option<ClientId> {
        self.client
    }

    /// Complete bound schedule, if supplied by dispatch.
    #[inline]
    pub const fn configuration(&self) -> Option<KernelConfiguration> {
        self.configuration
    }

    /// Pool available for scratch or packing, when attached by the caller.
    #[inline]
    pub const fn pool(&self) -> Option<&'a Arc<Pool>> {
        self.pool
    }

    /// Selected device instance, if supplied by dispatch.
    #[inline]
    pub const fn device(&self) -> Option<DeviceInstance> {
        self.device
    }

    /// Predecessors accepted by a dependency-capable device kernel.
    #[inline]
    pub const fn dependencies(&self) -> &'a [crate::Submission] {
        self.dependencies
    }

    #[inline]
    pub(crate) const fn with_dependencies(mut self, dependencies: &'a [crate::Submission]) -> Self {
        self.dependencies = dependencies;
        self
    }

    /// Run `body` on exactly `requested` workers of the bound grant.
    ///
    /// A live grant that is larger than `requested` publishes that subset.
    /// A request that exceeds the grant, the client limit, or placement fails
    /// before any rank runs. Worker reentry admits a one-worker team with rank zero.
    pub fn run_ranked<F: Fn(usize) + Sync>(
        &self,
        requested: usize,
        body: F,
    ) -> Result<(), TensorError> {
        if requested == 0 {
            return Err(TensorError::catalog("bound CPU team must contain a worker"));
        }

        if crate::runtime::in_cpu_worker() {
            if requested > 1 {
                return Err(TensorError::catalog(
                    "nested CPU team exceeds the bound worker",
                ));
            }
            body(0);
            return Ok(());
        }

        if let Some(grant) = self.grant {
            let client = self.client.unwrap_or(grant.client());
            let exact = grant.exact_team(client, requested)?;
            return exact.run(body);
        }

        if let Some(executor) = self.executor {
            let request = AdmissionRequest::new(
                self.client.unwrap_or(ClientId::HOME),
                requested,
                AdmissionPriority::Production,
            );
            return executor.scoped_with(request, |grant| {
                let exact = grant.exact_team(request.client(), requested)?;
                exact.run(body)
            })?;
        }

        if requested > 1 {
            return Err(TensorError::catalog(
                "bound CPU team exceeds the granted workers",
            ));
        }

        body(0);
        Ok(())
    }
}
