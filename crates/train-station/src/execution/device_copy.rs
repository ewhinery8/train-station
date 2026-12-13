//! Phases of one explicit device copy: staging, launch and publication.
//!
//! # Offset observation
//!
//! `Tensor::to_vec` and `Tensor::item` use `Value::copy_device`, which preserves the
//! layout: its checkout extent includes the original offset.
//! Arithmetic: a four-byte F32 tail at offset 64 MiB - 4 submits 64 MiB once,
//! needs 64 MiB of pinned staging and a 64 MiB host output in addition to its
//! retained device backing. Pool capacity/charge and residency are distinct.
//!
//! A contiguous native observation would retain the original lease, bind its address at
//! the logical offset, and download numel * dtype width once into offset-zero
//! staging/host output. It would have to retain the issuing backend/context and source
//! through terminal last access, preserve failure order and use the receiving runtime's
//! admission and pool. Explicit `to_device` stays layout-preserving, as do strided and
//! expanded inputs. Empty observations still realize producer errors without DMA.
//!
//! The counting test `device_submission` `logical_window_readback_counts_only_demanded_bytes`
//! records the prefix costs of the layout-preserving path.
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::execution::device::InTheBlock;
use crate::execution::value::{StorageState, Value};
use crate::kernel::KernelOutcome;
use crate::memory::{Allocation, AllocationRequest, StorageBody, StorageLease};
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, AllocationHandle, CPU_DEVICE, Device, DeviceInstance,
    MemoryDomain, MemoryKind, Runtime, Submission, SubmissionPermit, SubmissionResources,
};
use crate::{ErrorKind, TensorError};

/// Borrowed state shared by the phases of one explicit device copy.
#[derive(Clone, Copy)]
pub(super) struct DeviceCopy<'a> {
    pub(super) source: &'a Rc<Value>,
    pub(super) runtime: &'a Runtime,
    pub(super) backend: &'a Arc<dyn Device>,
    pub(super) backend_device: DeviceInstance,
    pub(super) device: DeviceInstance,
    pub(super) request: AllocationRequest,
    pub(super) bytes: usize,
}

impl<'a> DeviceCopy<'a> {
    /// Host source to device target: copy through pinned staging owned by the submission.
    pub(super) fn stage_host_input(
        &self,
        lease: &StorageLease,
        resources: &mut SubmissionResources,
    ) -> Result<AllocationHandle, TensorError> {
        let Self {
            runtime,
            backend,
            backend_device,
            bytes,
            ..
        } = *self;

        let mut staging = self.allocate_staging(backend, backend_device)?;
        host_copy(runtime, (lease, &mut staging), bytes)?;
        let staged = staging.into_lease();
        let handle = staged.device_handle();
        resources.retain(staged);

        Ok(handle)
    }

    /// Download through shared pinned staging or an independently owned host bridge.
    pub(super) fn stage_peer_input(
        &self,
        input: &AllocationHandle,
        (dependencies, resources): (&[Submission], &mut SubmissionResources),
    ) -> Result<AllocationHandle, TensorError> {
        let Self {
            source,
            runtime,
            backend,
            backend_device,
            bytes,
            ..
        } = *self;
        let catalog = runtime.catalog();

        // Download consumes initialized input before either a CPU bridge or
        // destination upload can read staging.
        for dependency in dependencies {
            dependency.wait()?;
        }

        let source_backend = catalog.device_backend(*source.device()).ok_or_else(|| {
            TensorError::new(ErrorKind::Device, "source device has no copy backend")
        })?;
        let staging = self.allocate_staging(source_backend, *source.device())?;
        let staging = staging.into_lease();
        let mut handle = staging.device_handle();

        let bridge =
            if Arc::ptr_eq(source_backend, backend) || backend.supports_staging_copy(&handle)? {
                None
            } else {
                // Reserve both staging owners before the first DMA. A provider
                // refusing its own pinned kind fails without a partial download.
                Some(self.allocate_staging(backend, backend_device)?)
            };

        let source_admission = runtime.admit_submission()?;
        // SAFETY: every predecessor completed, source is initialized,
        // and exclusive staging/source leases survive this terminal wait.
        let outcome = unsafe { source_backend.copy(&mut handle, input, bytes) }?;

        if let KernelOutcome::Submitted(submission) = outcome {
            submission.wait()?;
        }

        drop(source_admission);

        if let Some(mut bridge) = bridge {
            host_copy(runtime, (&staging, &mut bridge), bytes)?;
            // Neither source-staging owner escapes its completed CPU read.
            // Dropping both allows a tight budget to admit the device output.
            drop(handle);
            drop(staging);
            let staged = bridge.into_lease();
            let handle = staged.device_handle();
            resources.retain(staged);
            return Ok(handle);
        }

        resources.retain(staging);
        Ok(handle)
    }

    /// Check out the output, admit the launch and start the copy after the predecessors.
    pub(super) fn launch(
        &self,
        input: &AllocationHandle,
        (dependencies, mut resources): (Consist<Submission>, SubmissionResources),
    ) -> Result<(StorageLease, SubmissionPermit<'a>, Option<Submission>), TensorError> {
        let Self {
            source,
            runtime,
            backend,
            backend_device,
            device,
            request,
            bytes,
        } = *self;

        let source_host = source.device().memory_domain() == MemoryDomain::Host;
        let target_host = device.memory_domain() == MemoryDomain::Host;

        let output_request = if target_host && !source_host {
            AllocationRequest {
                device: backend_device,
                kind: MemoryKind::PinnedHost,
                ..request
            }
        } else {
            request
        };

        let allocation = if device.identity() == CPU_DEVICE && source_host {
            runtime.retry_storage(|| runtime.pool().checkout(&request))?
        } else {
            runtime.retry_storage(|| runtime.pool().checkout_device(&output_request, backend))?
        };

        let output = allocation.into_lease();
        let mut handle = output.device_handle();
        resources.retain(output.clone());

        let admission = runtime.admit_submission()?;
        // SAFETY: the output is unpublished and exclusively owned here, source
        // initialization follows the passed predecessors (or is already complete),
        // and pooled pinned staging serves any asynchronous host boundary. Both
        // handles and their original pool/context stay owned through completion.
        let outcome =
            unsafe { backend.copy_after((&mut handle, input), (bytes, dependencies.as_ref())) }?;

        for dependency in dependencies {
            resources.retain(dependency);
        }

        let submission = match outcome {
            KernelOutcome::Ready => None,
            KernelOutcome::Submitted(submission) => Some(submission.retaining(resources)),
        };

        Ok((output, admission, submission))
    }

    /// Finish a device-to-host download, then wrap the output in the copied value's storage.
    pub(super) fn publish(
        &self,
        (output, submission): (StorageLease, Option<Submission>),
        admission: SubmissionPermit<'_>,
    ) -> Result<Rc<Value>, TensorError> {
        let Self {
            source,
            runtime,
            device,
            request,
            bytes,
            ..
        } = *self;

        let source_host = source.device().memory_domain() == MemoryDomain::Host;
        let target_host = device.memory_domain() == MemoryDomain::Host;

        let (output, submission) = if target_host && !source_host {
            if let Some(submission) = submission {
                submission.wait()?;
            }
            let mut host = runtime.retry_storage(|| runtime.pool().checkout(&request))?;
            host_copy(runtime, (&output, &mut host), bytes)?;
            (host.into_lease(), None)
        } else {
            (output, submission)
        };

        let state = match submission {
            Some(submission) => {
                admission.publish(submission.clone());
                StorageState::InTheBlock(Box::new(InTheBlock::new(output, submission)))
            }
            None => StorageState::InTheClear(StorageBody::Shared(output)),
        };

        Ok(Value::copied(source, device, state))
    }

    fn allocate_staging(
        &self,
        backend: &Arc<dyn Device>,
        device: DeviceInstance,
    ) -> Result<Allocation, TensorError> {
        self.runtime.retry_storage(|| {
            self.runtime.pool().checkout_device(
                &AllocationRequest {
                    device,
                    kind: MemoryKind::PinnedHost,
                    ..self.request
                },
                backend,
            )
        })
    }
}

/// Host staging consumes the receiving client's admitted placement and budget.
fn host_copy(
    runtime: &Runtime,
    (source, destination): (&StorageLease, &mut Allocation),
    bytes: usize,
) -> Result<(), TensorError> {
    let client = runtime.cpu_client();
    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(client, 1, AdmissionPriority::Production),
        |grant| {
            let team = grant.exact_team(client, 1)?;
            team.place_serial(move || {
                // SAFETY: source is completed host-accessible storage; destination
                // is exclusive host/pinned backing with a proved prefix span. Raw
                // copying preserves opaque holes without observing them as values.
                unsafe {
                    ptr::copy_nonoverlapping(source.as_ptr(), destination.as_mut_ptr(), bytes);
                }
            })
        },
    )??;

    Ok(())
}
