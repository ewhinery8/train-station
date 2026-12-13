//! One backend explicitly accepts direct access across its registrations.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::kernel::KernelOutcome;
use train_station::memory::{AllocationRequest, MemoryPolicy};
use train_station::runtime::{AllocationHandle, CpuExecutionOptions, CpuThreading, Device};
use train_station::{BuiltinCpuProvider, Runtime, Tensor, TensorError};

use super::BITS;
use crate::support::{FOREIGN, Fake, State};

#[derive(Debug)]
struct Direct(Fake);

// SAFETY: all registered contexts use Fake's host-backed spans and ownership.
unsafe impl Device for Direct {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.0.allocate(request)
    }

    /// # Safety
    /// The caller supplies the unchanged Device::copy ownership contract.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: fake backing accepts these spans under the caller's contract.
        unsafe { self.0.copy(destination, source, bytes) }
    }

    fn supports_peer_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(true)
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.0.synchronize()
    }
}

#[test]
fn same_backend_direct_copy_needs_no_staging_with_two_live_buffers() {
    let state = Arc::new(State::default());
    let backend: Arc<dyn Device> = Arc::new(Direct(Fake(Arc::clone(&state))));

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap();
    let first = builder
        .register_shared_device_backend(FOREIGN, Arc::clone(&backend))
        .unwrap();
    let second = builder
        .register_shared_device_backend((FOREIGN).with_context("second"), backend)
        .unwrap();

    let runtime = builder.build().unwrap();
    let input = runtime.enter(|| {
        Tensor::from_iter(BITS.map(f32::from_bits), &[16])
            .unwrap()
            .to_device(&first)
            .unwrap()
    });

    let allocations = state.allocated.load(Ordering::SeqCst);
    let copies = state.launches.load(Ordering::SeqCst);
    runtime.set_memory_policy(MemoryPolicy::bounded(2 * 64, 0).unwrap());

    let output = input.to_device(&second).unwrap();
    assert_eq!(state.allocated.load(Ordering::SeqCst), allocations + 1);
    assert_eq!(state.launches.load(Ordering::SeqCst), copies + 1);
    assert_eq!(runtime.memory_stats().backing_charge(), 2 * 64);
    drop(input);
    runtime.set_memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap());

    assert_eq!(
        output
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        BITS
    );

    drop(output);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}
