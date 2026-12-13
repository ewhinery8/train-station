//! Device-resident generated code behind a compiled variant.
//!
//! The device analogue of [`NativeEntry`](crate::plan::NativeEntry): an optional provider generates
//! code for one non-CPU device at [`Runtime::compile`](crate::Runtime::compile) time and hands the
//! crate an entry that submits it as a device kernel. The crate owns guard selection, output
//! checkout, completion publication and the complete unfused device expression as the fallback; the
//! entry owns only its code.
use std::fmt;
use std::sync::Arc;

use crate::TensorError;
use crate::kernel::{
    CostInput, FallbackReason, KernelCall, KernelConfiguration, KernelIdentity, KernelOutcome,
    MAX_CANDIDATES, estimate_cost,
};
use crate::operation::OutputAlias;
use crate::plan::{
    Executable, Extension, GenerationRequest, Plan, clamped_worker_limit, compile::work::RegionWork,
};
use crate::runtime::CPU_DEVICE;

/// Callable device code behind a generated variant, submitted once per admitted invocation.
///
/// # Safety
/// Implementations promise that [`Self::run`]:
/// - reads only locations reachable through the call's input layouts and writes only the
///   call's fresh output allocations, every logical element of which is written before the
///   last-access event of the returned submission completes (strict numerics: no contraction,
///   reassociation or fast-math);
/// - returns a [`KernelOutcome::Submitted`] whose submission covers every access it started,
///   including after a partial launch failure, and whose own resources retain whatever the
///   code needs (module, context, constants) until that last access completes;
/// - on `Err` has started no access that outlives the call, or drains it first. The error is
///   terminal for the invocation: nothing reruns and no fallback runs after `run` was called.
///
/// The entry frees its module and context references in `Drop`, which runs only after the
/// last executable referencing it and every submission retaining it are gone.
/// [`Self::code_bytes`] reports the retained code truthfully.
pub unsafe trait DeviceEntry: fmt::Debug + Send + Sync + 'static {
    /// Submits the generated code for `call`, using the schedule at `ordinal` of
    /// [`Self::configurations`] (0 is the analytical default).
    ///
    /// # Errors
    /// A real execution failure, or a call outside the entry's guards.
    fn run(&self, call: KernelCall<'_>, ordinal: u8) -> Result<KernelOutcome, TensorError>;
    /// Finite complete schedules of the code, at most
    /// [`MAX_CANDIDATES`](crate::kernel::MAX_CANDIDATES). Empty means one opaque schedule.
    ///
    /// The first schedule is the analytical default and the others are the entry's tuning
    /// candidates. Every schedule must produce the same bits as the default: bounded tuning
    /// replays each on private outputs with fenced timing and quarantines any that differs.
    /// Parameters must differ between schedules, because a tuning record names a schedule by
    /// them and never by position, and should be marked replayable, otherwise the variant is
    /// not tuned. Every schedule must be launchable without further loading, so a trial has
    /// no first-use failure window.
    fn configurations(&self) -> &[KernelConfiguration];
    /// Whether the schedule at `ordinal` is legal for `elements` output elements. Pure and
    /// deterministic in its arguments: tuning proposes only admitted schedules and runs a
    /// recorded winner only where it is still admitted.
    fn admits(&self, ordinal: u8, elements: usize) -> bool;
    /// Bytes of retained code and constants, charged against the compile byte limit.
    fn code_bytes(&self) -> usize;
    /// Device capability and driver identity the code was generated for (for example compute
    /// capability, driver, instruction-set version and multiprocessor count), part of every
    /// tuning identity of the variant.
    fn target_key(&self) -> [u64; 2];
}

/// Device code and source-work knownness: no address, lease or launch binding.
pub(crate) struct DeviceNative {
    pub(crate) entry: Arc<dyn DeviceEntry>,
    pub(super) work_known: bool,
}

impl fmt::Debug for DeviceNative {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeviceNative")
            .field("entry", &self.entry)
            .finish()
    }
}

impl GenerationRequest<'_> {
    /// Wraps device code as an executable for this request; the crate assembles the plan.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the region has outputs that alias
    /// inputs, effects, no operation, no output or more than one, operands and outputs that are not
    /// all on one non-CPU device, or the entry enumerates more schedules than
    /// [`MAX_CANDIDATES`](crate::kernel::MAX_CANDIDATES).
    pub fn device_native(&self, entry: impl DeviceEntry) -> Result<Arc<Executable>, TensorError> {
        let region = self.region;
        let outputs: Vec<_> = region
            .outputs()
            .iter()
            .map(|slot| region.specs()[slot.index()].clone())
            .collect();
        let terminal = region
            .nodes()
            .last()
            .ok_or_else(|| TensorError::catalog("device entries need an operation"))?;
        let Some(device) = outputs.first().map(|spec| spec.device) else {
            return Err(TensorError::catalog("device entries need an output"));
        };

        if outputs.len() != 1
            || entry.configurations().len() > MAX_CANDIDATES
            || device == CPU_DEVICE
            || !region.effects().is_pure()
            || region
                .aliases()
                .iter()
                .any(|alias| *alias != OutputAlias::Fresh)
            || region.inputs().iter().any(|spec| spec.device != device)
        {
            return Err(TensorError::catalog(
                "device entries require pure, fresh, single-output regions on one non-CPU device",
            ));
        }

        let hardware = self.runtime.cpu_hardware();
        let work = RegionWork::new(region);

        let plan = Plan {
            source: Some(Arc::clone(self.definition)),
            tiled: None,
            scratch: Box::new([]),
            physical: None,
            operation: terminal.operation_id(),
            attributes: terminal.operation.snapshot(),
            inputs: region.inputs().into(),
            outputs: outputs.into(),
            numerics: region.numerics(),
            failure: region.failure(),
            aliases: region.aliases().into(),
            kernel: KernelIdentity {
                name: "generated_device",
                version: "1.0.0",
            },
            kernel_index: 0,
            configuration: entry
                .configurations()
                .first()
                .copied()
                .unwrap_or(KernelConfiguration::OPAQUE),
            hardware_epoch: hardware.epoch(),
            worker_limit: clamped_worker_limit(self.runtime),
            cost: estimate_cost(CostInput::from_work(1, work.facts, false)),
            fallback: FallbackReason::Selected,
            extension: Extension::Device(DeviceNative {
                entry: Arc::new(entry),
                work_known: work.operations.is_some(),
            }),
        };

        self.definition.validate_generated(self.region, &plan)?;
        plan.into_executable(self.runtime)
    }
}
