//! Pending-copy observations cannot reenter their own completion callback.
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use train_station::kernel::KernelOutcome;
use train_station::memory::AllocationRequest;
use train_station::runtime::{
    AllocationHandle, Completion, Device, EventId, StreamId, Submission, SubmissionResources,
};
use train_station::{Tensor, TensorError};

use super::support::{FOREIGN, Fake, State};

thread_local! {
    static OUTPUT: RefCell<Option<Tensor>> = const { RefCell::new(None) };
    static REJECTED: Cell<bool> = const { Cell::new(false) };
}

struct Observe;
// SAFETY: the underlying copy is synchronous; the callback has no device access.
unsafe impl Completion for Observe {
    fn wait(&self) -> Result<(), TensorError> {
        OUTPUT.with(|output| {
            if let Some(output) = output.borrow().as_ref() {
                REJECTED.set(output.eval().is_err());
            }
        });
        Ok(())
    }

    fn is_complete(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct Callback(Fake);
// SAFETY: delegates allocation and completes every copy before its callback.
unsafe impl Device for Callback {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.0.allocate(request)
    }

    /// # Safety
    /// The `Device::copy` contract is forwarded unchanged to the delegate.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: forwards the caller's exclusive destination and input lifetimes.
        unsafe { self.0.copy(destination, source, bytes) }?.wait()?;

        // SAFETY: no access remains; core captures the still-live allocation owners.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(destination.device(), 0), 1),
                Observe,
                SubmissionResources::new(),
            )
        }))
    }

    fn supports_dependencies(&self) -> bool {
        true
    }

    fn supports_fill(&self, dtype: &train_station::Dtype) -> bool {
        dtype == &train_station::F32_DTYPE
    }

    /// # Safety
    /// The caller retains the exclusive destination through terminal completion.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        assert!(!encoding.is_empty());
        assert!(bytes <= destination.capacity() && bytes.is_multiple_of(encoding.len()));

        for offset in (0..bytes).step_by(encoding.len()) {
            // SAFETY: fake host backing, exclusive destination and a whole-element span.
            unsafe {
                destination
                    .address()
                    .add(offset)
                    .copy_from_nonoverlapping(encoding.as_ptr(), encoding.len());
            }
        }

        // SAFETY: the writes are complete; the callback only observes owner-local state.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(destination.device(), 0), 2),
                Observe,
                SubmissionResources::new(),
            )
        }))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

#[test]
fn reentrant_pending_copy_is_poisoned_without_resurrection() {
    check_copy(false);
    check_copy(true);
}

#[test]
fn reentrant_empty_initialization_is_poisoned_without_publication() {
    for alias in [false, true] {
        REJECTED.set(false);

        let mut builder = train_station::Runtime::builder()
            .install(train_station::BuiltinCpuProvider)
            .unwrap();
        let device = builder
            .register_device_backend(FOREIGN, Callback(Fake(Arc::new(State::default()))))
            .unwrap();

        let runtime = builder.build().unwrap();
        let output = runtime
            .enter(|| {
                Tensor::empty_with(
                    &[3],
                    train_station::TensorOptions::default().with_device(device),
                )
            })
            .unwrap();

        OUTPUT.with(|slot| {
            *slot.borrow_mut() = Some(if alias {
                output.reshape(&[1, 3]).unwrap()
            } else {
                output.clone()
            })
        });

        assert!(output.eval().is_err());
        assert!(REJECTED.get());
        assert!(output.to_vec::<f32>().is_err());

        OUTPUT.with(|slot| slot.borrow_mut().take());
    }
}

fn check_copy(alias: bool) {
    REJECTED.set(false);

    let mut builder = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap();
    let device = builder
        .register_device_backend(FOREIGN, Callback(Fake(Arc::new(State::default()))))
        .unwrap();

    let runtime = builder.build().unwrap();
    let output = runtime.enter(|| Tensor::scalar(2.0f32).unwrap().to_device(&device).unwrap());

    OUTPUT.with(|slot| {
        *slot.borrow_mut() = Some(if alias {
            output.reshape(&[1]).unwrap()
        } else {
            output.clone()
        })
    });

    assert!(output.eval().is_err());
    assert!(REJECTED.get());
    assert!(output.eval().is_err());

    OUTPUT.with(|slot| slot.borrow_mut().take());
}

struct CopyAfter {
    source: *const u8,
    outputs: [*mut u8; 2],
    bytes: usize,
    dependencies: Vec<Submission>,
}
// SAFETY: core retains the exact allocation bindings through last access.
unsafe impl Send for CopyAfter {}
// SAFETY: core serializes wait; polling never reads or writes the buffers.
unsafe impl Sync for CopyAfter {}
// SAFETY: predecessor success precedes all accesses; errors skip all writes.
// Completion returns only after every copy and its owner callback finishes.
unsafe impl Completion for CopyAfter {
    fn wait(&self) -> Result<(), TensorError> {
        for dependency in &self.dependencies {
            dependency.wait()?;
        }

        for output in self.outputs {
            // SAFETY: checked initialized span and exclusive complete output bindings.
            unsafe {
                std::ptr::copy_nonoverlapping(self.source, output, self.bytes);
            }
        }

        Observe.wait()
    }

    fn is_complete(&self) -> bool {
        false
    }
}

struct CallbackPair;
// SAFETY: byte-preserving full initialization of two exclusive fake F32 outputs.
// Its callback has no memory accesses and returns terminal last-access completion.
unsafe impl train_station::kernel::Kernel for CallbackPair {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    const ACCEPTS_DEPENDENCIES: bool = true;
    fn supports(&self, _: &(), signature: train_station::kernel::KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.inputs[0].device == FOREIGN
            && signature.inputs[0].dtype == train_station::F32_DTYPE.identity()
            && signature.inputs[0].layout.is_contiguous()
    }

    fn run(
        &self,
        _: &(),
        mut call: train_station::kernel::KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let offset = call.inputs()[0].spec().layout.byte_offset();
        let completion = CopyAfter {
            source: call.inputs()[0].as_ptr().wrapping_add(offset),
            bytes: call.inputs()[0].spec().layout.numel() * 4,
            dependencies: call.dependencies().to_vec(),
            outputs: [
                call.outputs()[0].as_mut_ptr(),
                call.outputs()[1].as_mut_ptr(),
            ],
        };

        // SAFETY: CopyAfter waits every predecessor before access, completes both
        // writes and the callback, with core-owned allocations attached before wait.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(call.device().unwrap(), 0), 2),
                completion,
                SubmissionResources::new(),
            )
        }))
    }
}

fn pair_runtime() -> (train_station::Runtime, train_station::DeviceInstance) {
    let mut builder = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Callback(Fake(Arc::new(State::default()))))
        .unwrap();

    let identity = train_station::operation::OperationIdentity {
        name: "callback-pair",
        version: "1.0.0",
    };

    builder
        .register_operation::<super::kernel::Pair>(train_station::operation::OperationSpec {
            identity,
            domain: train_station::operation::OperationDomain::ANY,
            input_arity: train_station::operation::Arity::Exact(1),
            failure: train_station::operation::FailureBehavior::ContentTotal,
            aliases: &[
                train_station::operation::OutputAlias::Fresh,
                train_station::operation::OutputAlias::Fresh,
            ],
            effects: train_station::operation::EffectSet::PURE,
        })
        .unwrap();

    builder
        .register_kernel(
            train_station::kernel::KernelSpec {
                operation: identity,
                identity: train_station::kernel::KernelIdentity {
                    name: identity.name,
                    version: "1.0.0",
                },
                priority: 0,
                provider: train_station::runtime::ProviderIdentity::of::<CallbackPair>("1.0.0"),
            },
            CallbackPair,
        )
        .unwrap();

    (builder.build().unwrap(), device)
}

#[test]
fn reentrant_sibling_output_observation_poisons_shared_submission() {
    REJECTED.set(false);
    let (runtime, device) = pair_runtime();
    let source = runtime.enter(|| Tensor::scalar(3.0f32).unwrap().to_device(&device).unwrap());
    source.eval().unwrap();
    let (first, second) = source.apply(super::kernel::Pair).unwrap();

    OUTPUT.with(|slot| *slot.borrow_mut() = Some(second.clone()));

    assert!(first.eval().is_err());
    assert!(REJECTED.get());
    assert!(second.eval().is_err());
    OUTPUT.with(|slot| slot.borrow_mut().take());
}

#[test]
fn predecessor_callback_cannot_reenter_indirect_owner_wait() {
    REJECTED.set(false);
    let (runtime, device) = pair_runtime();
    let source = runtime.enter(|| Tensor::scalar(3.0f32).unwrap().to_device(&device).unwrap());
    let (first, second) = source.apply(super::kernel::Pair).unwrap();

    OUTPUT.with(|slot| *slot.borrow_mut() = Some(source.clone()));

    // First's completion waits its predecessor directly on this thread. The
    // predecessor's callback observes source, whose Value guard is still idle.
    assert!(first.eval().is_err());
    assert!(REJECTED.get());
    assert!(source.eval().is_err());
    assert!(second.eval().is_err());
    OUTPUT.with(|slot| slot.borrow_mut().take());
}
