//! Running one kernel configuration: the production launch and its private replays.
//!
//! Production and trial runs share [`run_bound`], so a trial times the same span a
//! production call does: output checkout, grant, kernel, team join. A trial writes only
//! private output blocks that it declares before the grant scope, so they drop after the
//! team has joined.

use std::any::Any;
use std::sync::Arc;

use crate::consist::Consist;
use crate::error::TensorError;
use crate::execution::publish::{HeldBlock, OutputPlan, checkout_output};
use crate::kernel::{
    KernelCall, KernelConfiguration, KernelDescriptor, KernelInput, KernelOutcome, KernelOutput,
};
use crate::memory::Pool;
use crate::operation::{Numerics, OutputAlias};
use crate::runtime::{ClientId, CpuExecutor, DeviceInstance, Runtime, ScopedNumeric, TeamGrant};

/// What a launch runs besides its configuration and buffers.
pub(super) struct Launch<'a> {
    pub(super) runtime: &'a Runtime,
    pub(super) kernel: &'a KernelDescriptor,
    pub(super) attributes: &'a (dyn Any + Send + Sync),
    pub(super) numerics: Numerics,
    pub(super) device: Option<&'a DeviceInstance>,
}

/// Runs the kernel on a bound exact team, on the occupied worker when placement says so.
///
/// Shared by production dispatch and private trials so both use the same launch path.
#[inline(always)]
pub(super) fn run_bound<'a>(
    launch: &Launch<'a>,
    exact: &'a TeamGrant<'a>,
    call: (
        &'a [KernelInput<'a>],
        &'a mut [KernelOutput<'a>],
        KernelConfiguration,
    ),
) -> Result<KernelOutcome, TensorError> {
    let (inputs, outputs, configuration) = call;
    let runtime = launch.runtime;
    // Live grant + Runtime borrow cover the executor; no Arc strong-count bump.
    let executor = runtime.cpu_executor().as_ref();
    let client = runtime.cpu_client();
    let pool = runtime.pool();
    let device = launch.device.copied();

    if exact.places_on_worker() {
        exact.place_numeric(PlacedKernel {
            kernel: launch.kernel,
            attributes: launch.attributes,
            inputs,
            outputs,
            numerics: launch.numerics,
            cpu_features: runtime.cpu_features(),
            configuration,
            executor,
            client,
            pool,
            device,
        })
    } else {
        let mut call = KernelCall::new(inputs, outputs, launch.numerics)
            .with_cpu_features(runtime.cpu_features())
            .on_executor(executor)
            .for_client(client)
            .with_grant(exact)
            .with_configuration(configuration)
            .with_pool(pool);
        if let Some(device) = device {
            call = call.with_device(device);
        }
        launch.kernel.run(launch.attributes, call)
    }
}

pub(super) struct PlacedKernel<'a> {
    pub(super) kernel: &'a KernelDescriptor,
    pub(super) attributes: &'a (dyn Any + Send + Sync),
    pub(super) inputs: &'a [KernelInput<'a>],
    pub(super) outputs: &'a mut [KernelOutput<'a>],
    pub(super) numerics: Numerics,
    pub(super) cpu_features: crate::runtime::CpuFeatures,
    pub(super) configuration: KernelConfiguration,
    pub(super) executor: &'a CpuExecutor,
    pub(super) client: ClientId,
    pub(super) pool: &'a Arc<Pool>,
    pub(super) device: Option<DeviceInstance>,
}

// SAFETY: owner parks until the worker finishes; input leases and output
// allocations outlive the join; outputs are exclusive; kernel and attributes
// are Send+Sync; no grant Cells or owner `Rc`/`Runtime` handles are moved.
unsafe impl Send for PlacedKernel<'_> {}

// SAFETY: same joined-placement contract as `Send`; `Kernel::run` may write the
// exclusive outputs and read the leased inputs on the placed worker.
unsafe impl ScopedNumeric for PlacedKernel<'_> {
    type Output = KernelOutcome;
    fn run(self) -> Result<Self::Output, TensorError> {
        let mut call = KernelCall::new(self.inputs, self.outputs, self.numerics)
            .with_cpu_features(self.cpu_features)
            .on_executor(self.executor)
            .for_client(self.client)
            .with_configuration(self.configuration)
            .with_pool(self.pool);
        if let Some(device) = self.device {
            call = call.with_device(device);
        }
        self.kernel.run(self.attributes, call)
    }
}

/// One empty slot per output, for [`checkout_outputs`] to fill in place.
#[inline]
pub(super) fn output_slots(
    outputs: &[OutputPlan],
    aliases: &[OutputAlias],
) -> Consist<Option<HeldBlock>> {
    Consist::gather(outputs.iter().zip(aliases).map(|_| None))
}

/// Fresh output blocks plus the optional-ownership scratch feasibility probe. Blocks are
/// checked out into the caller's empty `slots`, so no block list moves. Any partially
/// acquired block drops before the error returns.
pub(super) fn checkout_outputs(
    runtime: &Runtime,
    plans: (&[OutputPlan], &[OutputAlias]),
    (slots, exact, scratch): (&mut [Option<HeldBlock>], bool, u64),
) -> Result<(), TensorError> {
    let acquired = fill_outputs(runtime, plans, (slots, exact, scratch));

    if acquired.is_err() {
        slots.iter_mut().for_each(|slot| *slot = None);
    }

    acquired
}

#[inline]
fn fill_outputs(
    runtime: &Runtime,
    (outputs, aliases): (&[OutputPlan], &[OutputAlias]),
    (slots, exact, scratch): (&mut [Option<HeldBlock>], bool, u64),
) -> Result<(), TensorError> {
    for ((plan, alias), slot) in outputs.iter().zip(aliases).zip(slots) {
        if matches!(alias, OutputAlias::Fresh) {
            *slot = Some(HeldBlock::new(checkout_output(runtime, plan, exact)?));
        }
    }

    if scratch != 0 {
        runtime.check_optional_scratch(scratch)?;
    }

    Ok(())
}

/// Why a trial run produced no timing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Fault {
    /// The granted team is smaller than the schedule needs.
    Unfit,
    /// Private output blocks exceed the budget or could not be checked out.
    Memory,
    /// The kernel returned an error.
    Failed,
}
