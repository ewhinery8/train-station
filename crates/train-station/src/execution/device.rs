//! Explicit device copies and observation of in-flight storage.
use std::cell::{Cell, RefCell};
use std::mem;
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::execution::device_copy::DeviceCopy;
use crate::execution::lifecycle::submit_pending;
use crate::execution::ownership::Ownership;
use crate::execution::publish::{HeldBlock, Publication, publish_output, shared_input};
use crate::execution::shell::allocate_value;
use crate::execution::value::{
    Destinations, ExecState, Execution, Inputs, REENTRANT_REALIZE, StorageState, Value,
};
use crate::memory::{Allocation, AllocationRequest, StorageBody, StorageLease, payload_alignment};
use crate::operation::OutputAlias;
use crate::runtime::{
    CPU_DEVICE, DeviceInstance, MemoryDomain, MemoryKind, Runtime, Submission, SubmissionPermit,
    SubmissionResources,
};
use crate::{ErrorKind, TensorError};

/// Async pending storage; InTheBlock occupies the device until last access.
#[derive(Clone)]
pub(super) struct InTheBlock {
    pub(super) lease: StorageLease,
    pub(super) submission: Submission,
    observing: Rc<Cell<Observation>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Observation {
    Idle,
    Waiting,
    Reentrant,
}

impl InTheBlock {
    pub(super) fn new(lease: StorageLease, submission: Submission) -> Self {
        Self {
            lease,
            submission,
            observing: Rc::new(Cell::new(Observation::Idle)),
        }
    }
}

impl Value {
    pub(super) fn pending_state(&self) -> Option<InTheBlock> {
        match &*self.storage.borrow() {
            StorageState::InTheBlock(pending) => Some((**pending).clone()),
            _ => None,
        }
    }

    pub(super) fn dependency(&self) -> Option<Submission> {
        match &*self.storage.borrow() {
            StorageState::InTheBlock(pending) => Some(pending.submission.clone()),
            _ => None,
        }
    }
}

impl Value {
    pub(super) fn finish_pending(&self) -> Result<(), TensorError> {
        let pending = {
            let storage = self.storage.borrow();
            match &*storage {
                StorageState::InTheBlock(pending) => {
                    if pending.observing.get() != Observation::Idle
                        || pending.submission.waiting_here()
                    {
                        pending.observing.set(Observation::Reentrant);
                        pending.submission.poison();
                        Err(TensorError::execution(REENTRANT_REALIZE))
                    } else {
                        pending.observing.set(Observation::Waiting);
                        Ok(Some((**pending).clone()))
                    }
                }
                StorageState::BadOrder(error) => Err(error.clone()),
                _ => Ok(None),
            }
        };

        let pending = match pending {
            Ok(pending) => pending,
            Err(error) => {
                self.install_state(StorageState::BadOrder(error.clone()));
                return Err(error);
            }
        };

        if let Some(pending) = pending {
            let result = pending.submission.wait();
            let result = if pending.observing.get() == Observation::Reentrant {
                Err(TensorError::execution(REENTRANT_REALIZE))
            } else {
                pending.observing.set(Observation::Idle);
                result
            };

            if let StorageState::BadOrder(error) = &*self.storage.borrow() {
                return Err(error.clone());
            }

            match result {
                Ok(()) => {
                    self.install_state(StorageState::InTheClear(StorageBody::Shared(
                        pending.lease,
                    )));
                    if let Some(execution) = &self.execution {
                        execution.state.set(ExecState::InTheClear);
                    }
                }
                Err(error) => {
                    self.install_state(StorageState::BadOrder(error.clone()));
                    return Err(error);
                }
            }
        }

        Ok(())
    }

    pub(super) fn copied(
        source: &Rc<Self>,
        device: DeviceInstance,
        storage: StorageState,
    ) -> Rc<Self> {
        allocate_value(Self {
            ownership: Ownership::new(),
            runtime: Some(source.runtime().clone()),
            dtype: source.dtype(),
            layout: source.layout().clone(),
            device: device.id(),
            storage: RefCell::new(storage),
            execution: None,
            #[cfg(test)]
            output_ordinal: 0,
        })
    }

    pub(crate) fn copy_device(
        source: &Rc<Self>,
        device: DeviceInstance,
    ) -> Result<Rc<Self>, TensorError> {
        let runtime = source.runtime();
        let catalog = runtime.catalog();
        let source_host = source.device().memory_domain() == MemoryDomain::Host;
        let target_host = device.memory_domain() == MemoryDomain::Host;

        let backend_device = if device.identity() == CPU_DEVICE {
            *source.device()
        } else {
            device
        };

        let backend = catalog
            .device_backend(backend_device)
            .ok_or_else(|| TensorError::new(ErrorKind::Device, "device has no copy backend"))?;
        let dependent = catalog.device_accepts_dependencies(backend_device) && !source_host;

        submit_pending(source)?;
        if !dependent {
            source.finish_pending()?;
        }

        let dependencies: Consist<_> = source.dependency().into_iter().collect();
        let lease = shared_input(source)?;
        let dtype = runtime.dtype(source.dtype()).expect("bound dtype");
        let bytes = source.layout().checkout_bytes(dtype.width());

        let request = AllocationRequest {
            bytes,
            alignment: payload_alignment(bytes, dtype.alignment()),
            device,
            kind: MemoryKind::for_device(device),
        };

        if bytes == 0 {
            source.finish_pending()?;
            // No foreign address is touched for an empty logical value.
            let lease = Allocation::empty_request(&request)?.into_lease();
            return Ok(Self::copied(
                source,
                device,
                StorageState::InTheClear(StorageBody::Shared(lease)),
            ));
        }

        let mut resources = SubmissionResources::new();
        resources.retain(lease.clone());
        resources.retain(Arc::clone(catalog));

        let copy = DeviceCopy {
            source,
            runtime,
            backend,
            backend_device,
            device,
            request,
            bytes,
        };

        let input = if source_host && !target_host {
            copy.stage_host_input(&lease, &mut resources)?
        } else {
            let input = lease.device_handle();
            if !source_host && !target_host && !backend.supports_peer_copy(&input)? {
                copy.stage_peer_input(&input, (dependencies.as_ref(), &mut resources))?
            } else {
                input
            }
        };

        let (output, admission, submission) = copy.launch(&input, (dependencies, resources))?;
        copy.publish((output, submission), admission)
    }
}

/// Core-owned launch bindings. Drop drains before any partially moved owner.
pub(super) struct PendingCall<'a> {
    pub(super) submission: Submission,
    pub(super) allocations: Consist<Option<HeldBlock>>,
    pub(super) inputs: &'a [Rc<Value>],
    pub(super) aliases: &'a [OutputAlias],
    pub(super) resources: SubmissionResources,
    pub(super) asynchronous: bool,
    pub(super) armed: bool,
    pub(super) admission: Option<SubmissionPermit<'a>>,
}

impl Drop for PendingCall<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.submission.wait();
        }
    }
}

pub(super) fn finish_dispatch(
    execution: &Execution,
    (runtime, live): (&Runtime, Option<&Rc<Value>>),
    mut pending: PendingCall<'_>,
) -> Result<(), TensorError> {
    pending.resources.retain(Arc::clone(runtime.catalog()));
    for input in pending.inputs {
        pending.resources.retain(shared_input(input)?);
    }

    let resources = &mut pending.resources;

    let outputs: Consist<_> = pending
        .allocations
        .as_mut()
        .iter_mut()
        .zip(pending.aliases)
        .map(|(allocation, alias)| {
            let lease = match allocation.take() {
                Some(held) => held.release().into_lease(),
                None => {
                    let OutputAlias::ViewOf { input } = *alias else {
                        unreachable!("validated alias")
                    };
                    shared_input(&pending.inputs[input as usize])?
                }
            };
            resources.retain(lease.clone());
            Ok(lease)
        })
        .collect::<Result<_, TensorError>>()?;

    let submission = pending
        .submission
        .clone()
        .retaining(mem::take(&mut pending.resources));
    pending.armed = false;

    if pending.asynchronous {
        pending
            .admission
            .take()
            .expect("reserved device submission")
            .publish(submission.clone());

        let observing = Rc::new(Cell::new(Observation::Idle));
        for (ordinal, lease) in outputs.into_iter().enumerate() {
            publish_pending(
                execution,
                ordinal,
                InTheBlock {
                    lease,
                    submission: submission.clone(),
                    observing: Rc::clone(&observing),
                },
            );
        }

        execution.inputs.replace(Inputs::Empty);
        execution.state.set(ExecState::InTheBlock);
        return Ok(());
    }

    execution.state.set(ExecState::InTheBlock);
    submission.wait()?;

    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    let publication = Publication { execution, live };
    for (ordinal, lease) in outputs.into_iter().enumerate() {
        publish_output(publication, ordinal, StorageBody::Shared(lease));
    }

    execution.inputs.replace(Inputs::Empty);
    execution.state.set(ExecState::InTheClear);
    Ok(())
}

pub(super) fn publish_pending(execution: &Execution, ordinal: usize, pending: InTheBlock) {
    let slot = match &execution.destinations {
        Destinations::One { value, .. } => value,
        Destinations::Many(slots) => &slots[ordinal].value,
    };

    if let Some(value) = crate::execution::value::output_value(slot) {
        value.install_state(StorageState::InTheBlock(Box::new(pending)));
    }
}
