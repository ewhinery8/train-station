//! Output plans, fresh-output checkout, and publication.

use std::rc::Rc;

use crate::consist::Consist;
use crate::dtype::CatalogDtypeId;
use crate::error::{ErrorKind, TensorError};
use crate::execution::value::{
    DeferredOutput, Destinations, Execution, StorageState, Value, output_value,
};
use crate::kernel::{KernelInput, KernelOutput};
use crate::layout::Layout;
use crate::memory::{Allocation, AllocationRequest, StorageBody, StorageLease, payload_alignment};
use crate::operation::{OutputAlias, TensorSpec};
use crate::runtime::{CPU_DEVICE, DeviceInstance, MemoryKind, Runtime};

pub(super) fn snapshot_inputs(execution: &Execution) -> Consist<Rc<Value>> {
    execution.inputs.borrow().clone()
}

pub(super) fn snapshot_outputs(execution: &Execution) -> Consist<OutputPlan<'_>> {
    match &execution.destinations {
        Destinations::One { value, .. } => Consist::One([OutputPlan::Live(
            output_value(value).expect("observed output stays alive"),
        )]),
        Destinations::Many(slots) => slots
            .iter()
            .map(|slot| match output_value(&slot.value) {
                Some(value) => OutputPlan::Live(value),
                None => OutputPlan::Retained(&slot.spec),
            })
            .collect(),
    }
}

pub(super) fn input_span(value: &Value) -> Result<(*const u8, usize), TensorError> {
    match &*value.storage.borrow() {
        StorageState::InTheClear(body) => Ok(body.bytes()),
        StorageState::BadOrder(error) => Err(error.clone()),
        StorageState::InTheBlock(pending) => Ok((pending.lease.as_ptr(), pending.lease.capacity())),
        StorageState::OnSheet | StorageState::Uninitialized(_) | StorageState::Initializing => {
            Err(TensorError::new(ErrorKind::Execution, "input is not ready"))
        }
    }
}

pub(super) fn shared_input(value: &Value) -> Result<StorageLease, TensorError> {
    let mut storage = value.storage.borrow_mut();
    match &mut *storage {
        StorageState::InTheClear(body) => Ok(body.share()),
        StorageState::BadOrder(error) => Err(error.clone()),
        StorageState::InTheBlock(pending) => Ok(pending.lease.clone()),
        StorageState::OnSheet | StorageState::Uninitialized(_) | StorageState::Initializing => {
            Err(TensorError::new(ErrorKind::Execution, "input is not ready"))
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Publication<'a> {
    pub(super) execution: &'a Execution,
    pub(super) live: Option<&'a Rc<Value>>,
}

pub(super) fn publish_output(publication: Publication<'_>, ordinal: usize, body: StorageBody) {
    if ordinal == 0
        && let Some(value) = publication.live
        && publication.execution.single_destination()
    {
        value.install_state(StorageState::InTheClear(body));
        return;
    }

    let slot = match &publication.execution.destinations {
        Destinations::One { value, .. } => value,
        Destinations::Many(slots) => &slots[ordinal].value,
    };
    if let Some(value) = output_value(slot) {
        value.install_state(StorageState::InTheClear(body));
        return;
    }

    drop(body);
}

#[inline(always)]
pub(super) fn input_spec(value: &Value) -> TensorSpec<&Layout> {
    TensorSpec::new(
        value
            .runtime()
            .dtype(value.dtype())
            .expect("validated dtype")
            .identity(),
        value.layout(),
        value.device().identity(),
    )
}

pub(super) fn checkout_output(
    runtime: &Runtime,
    plan: &OutputPlan<'_>,
    exact: bool,
) -> Result<Allocation, TensorError> {
    let spec = plan.spec(runtime);
    let dtype = runtime.dtype(plan.dtype()).expect("validated output dtype");
    let bytes = spec.layout.checkout_bytes(dtype.width());
    let request = AllocationRequest {
        kind: MemoryKind::Host,
        bytes,
        alignment: payload_alignment(bytes, dtype.alignment()),
        device: plan.device(),
    };

    let allocation = if !spec.device.same_as(CPU_DEVICE) {
        let backend = runtime
            .catalog()
            .device_backend(plan.device())
            .ok_or_else(|| {
                TensorError::new(ErrorKind::Device, "device has no allocation backend")
            })?;
        let request = AllocationRequest {
            kind: MemoryKind::for_device(plan.device()),
            ..request
        };
        runtime.pool().checkout_device(&request, backend)
    } else if exact {
        runtime.pool().checkout_unique_exact(&request)
    } else {
        runtime.pool().checkout_unique(&request)
    }?;

    allocation.bind_layout(spec.layout, dtype.width())?;
    Ok(allocation)
}

pub(super) enum OutputPlan<'a> {
    Borrow(&'a Value),
    Live(Rc<Value>),
    Retained(&'a DeferredOutput),
}

impl OutputPlan<'_> {
    #[inline]
    pub(super) fn dtype(&self) -> CatalogDtypeId {
        match self {
            Self::Borrow(value) => value.dtype(),
            Self::Live(value) => value.dtype(),
            Self::Retained(spec) => spec.dtype,
        }
    }

    #[inline]
    pub(super) fn device(&self) -> DeviceInstance {
        *self.device_ref()
    }

    /// The device in place, for callers that only inspect or borrow it.
    #[inline]
    pub(super) fn device_ref(&self) -> &DeviceInstance {
        match self {
            Self::Borrow(value) => value.device(),
            Self::Live(value) => value.device(),
            Self::Retained(spec) => &spec.device,
        }
    }

    #[inline(always)]
    pub(super) fn spec(&self, runtime: &Runtime) -> TensorSpec<&Layout> {
        let (dtype, device, layout) = match self {
            Self::Borrow(value) => (value.dtype(), value.device().identity(), value.layout()),
            Self::Live(value) => (value.dtype(), value.device().identity(), value.layout()),
            Self::Retained(spec) => (spec.dtype, spec.device.identity(), &spec.layout),
        };
        TensorSpec::new(
            runtime.dtype(dtype).expect("validated dtype").identity(),
            layout,
            device,
        )
    }
}

/// Fresh output held until publication, retaining its issuing pool identity.
pub(super) struct HeldBlock {
    allocation: Allocation,
}

impl HeldBlock {
    #[inline]
    pub(super) const fn new(allocation: Allocation) -> Self {
        Self { allocation }
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const u8 {
        self.allocation.as_ptr()
    }

    #[inline]
    pub(super) fn allocation_mut(&mut self) -> &mut Allocation {
        &mut self.allocation
    }

    #[inline]
    pub(super) fn release(self) -> Allocation {
        self.allocation
    }
}

/// Binds fresh/aliased outputs within one launch's borrow lifetime.
pub(super) fn bind_outputs<'a>(
    (runtime, outputs, aliases): (&Runtime, &'a [OutputPlan<'_>], &[OutputAlias]),
    (allocations, inputs): (&mut [Option<HeldBlock>], &[KernelInput<'a>]),
) -> Consist<KernelOutput<'a>> {
    // One output is built in the returned list; an iterator would move it there twice.
    if let ([plan], [allocation], [alias]) = (outputs, &mut *allocations, aliases) {
        return Consist::One([bind_output(runtime, (plan, *alias), (allocation, inputs))]);
    }

    outputs
        .iter()
        .zip(allocations)
        .zip(aliases)
        .map(|((plan, allocation), alias)| {
            bind_output(runtime, (plan, *alias), (allocation, inputs))
        })
        .collect()
}

#[inline(always)]
fn bind_output<'a>(
    runtime: &Runtime,
    (plan, alias): (&'a OutputPlan<'_>, OutputAlias),
    (allocation, inputs): (&mut Option<HeldBlock>, &[KernelInput<'a>]),
) -> KernelOutput<'a> {
    match alias {
        OutputAlias::ViewOf { input } => {
            KernelOutput::alias(inputs[input as usize], input as usize)
        }
        OutputAlias::Fresh => {
            let allocation = allocation
                .as_mut()
                .expect("fresh output allocation")
                .allocation_mut();
            // SAFETY: exclusive allocation covers the validated output layout;
            // binding lifetime is bounded by the synchronous launch's owners.
            unsafe {
                KernelOutput::new(
                    plan.spec(runtime),
                    allocation.as_mut_ptr(),
                    allocation.capacity(),
                )
            }
        }
    }
}
