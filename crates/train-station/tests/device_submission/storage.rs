//! Device allocation rollback and explicit peer/CPU copies.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::memory::{AllocationRequest, DeviceFrame};
use train_station::runtime::{EventId, MemoryKind, StreamId, Submission, SubmissionResources};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

use super::support::{FOREIGN, Fake, Finished, State};

#[test]
fn failed_retirement_wait_retires_the_ready_block_exactly_once() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    let frame = DeviceFrame::acquire(runtime.pool(), &backend, &[request]).unwrap();

    // SAFETY: synthetic submission has no accesses; its event is already open and
    // terminal, so a later cross-stream wait reports device loss.
    let submission = unsafe {
        Submission::new(
            EventId::new(StreamId::new(device, 3), 9),
            Finished(Arc::clone(&state)),
            SubmissionResources::new(),
        )
    };

    state.retired.open();
    state.fail.store(true, Ordering::Release);

    // SAFETY: the event follows every access; the submission does not own the frame.
    unsafe {
        frame.retire(submission);
    }
    let before = runtime.memory_diagnostics();
    let other = StreamId::new(device, 4);

    // SAFETY: the call fails before any binding is handed out.
    let error = unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, other), &[request]) }
        .err()
        .unwrap();

    let after = runtime.memory_diagnostics();

    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(after.header_destroys, before.header_destroys + 1);
    assert_eq!(after.header_allocs, after.header_destroys);
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.takes, before.takes);
    assert_eq!(after.misses, before.misses + 1);
    assert_eq!(after.returns, before.returns);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(runtime.memory_stats().cached_charge(), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}

#[test]
fn device_scratch_pressure_rolls_back_and_empty_kinds_do_not_allocate() {
    let state = Arc::new(State::default());
    let mut builder = Runtime::builder()
        .memory_policy(train_station::memory::MemoryPolicy::bounded(128, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap();

    let backend = Fake(Arc::clone(&state));
    let device = builder
        .register_device_backend(FOREIGN, backend.clone())
        .unwrap();

    let runtime = builder.build().unwrap();
    let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);

    assert_eq!(
        DeviceFrame::acquire(runtime.pool(), &backend, &[request; 3])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Allocation
    );
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );

    let allocations = state.allocated.load(Ordering::SeqCst);
    for kind in [
        MemoryKind::Device,
        MemoryKind::PinnedHost,
        MemoryKind::Managed,
    ] {
        let frame = DeviceFrame::acquire(
            runtime.pool(),
            &backend,
            &[(request).with_bytes(0).with_kind(kind)],
        )
        .unwrap();
        assert_eq!(frame.allocation(0).unwrap().capacity(), 0);
        assert_eq!(frame.allocation(0).unwrap().kind(), kind);
    }

    assert_eq!(state.allocated.load(Ordering::SeqCst), allocations);
}

#[test]
fn peer_copy_and_cpu_device_ready_boundary_preserve_encodings() {
    use train_station::runtime::Device;

    let state = Arc::new(State::default());
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let first = builder
        .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
        .unwrap();
    let second = builder
        .register_device_backend(
            (FOREIGN).with_context("second"),
            FillDevice {
                backing: Fake(Arc::clone(&state)),
                fills: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            },
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let source = Tensor::from_iter([1.5f32, -2.0], &[2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let peer = source
            .to_device(&first)
            .unwrap()
            .to_device(&second)
            .unwrap();

        assert_eq!(peer.device(), &second);
        assert_eq!(peer.to_vec::<f32>().unwrap(), [1.5, -2.0]);

        let cpu = runtime.cpu_device().unwrap();
        peer.to_device(cpu)
            .unwrap()
            .backward_with(
                train_station::BackwardOptions::new()
                    .with_seed(Tensor::from_iter([0.5f32, -0.25], &[2]).unwrap())
                    .with_retain(false),
            )
            .unwrap();
        assert_eq!(
            source.grad().unwrap().to_vec::<f32>().unwrap(),
            [0.5, -0.25]
        );

        let request = AllocationRequest::new(4, 4, *cpu).with_kind(MemoryKind::Host);
        let input = train_station::runtime::CpuDevice
            .allocate(&request)
            .unwrap();
        let mut output = train_station::runtime::CpuDevice
            .allocate(&request)
            .unwrap();

        // SAFETY: newly allocated unique input has one aligned initialized F32;
        // output is exclusive and both handles remain alive until synchronous Ready.
        unsafe {
            input.address().cast::<f32>().write(-0.0);
            assert!(matches!(
                train_station::runtime::CpuDevice
                    .copy(&mut output, &input, 4)
                    .unwrap(),
                train_station::kernel::KernelOutcome::Ready
            ));
            assert_eq!(
                output.address().cast::<f32>().read().to_bits(),
                (-0.0f32).to_bits()
            );
        }

        train_station::runtime::CpuDevice.deallocate(input);
        train_station::runtime::CpuDevice.deallocate(output);
    });
}

#[derive(Debug)]
struct FillDevice {
    backing: Fake,
    fills: Arc<std::sync::atomic::AtomicUsize>,
}

// SAFETY: allocation/copy delegate to the controlled backend; fill only writes
// exclusive host-backed fake device storage and returns terminal completion.
unsafe impl train_station::runtime::Device for FillDevice {
    fn allocate(
        &self,
        request: &AllocationRequest,
    ) -> Result<train_station::runtime::AllocationHandle, train_station::TensorError> {
        self.backing.allocate(request)
    }

    /// # Safety
    /// The `Device::copy` contract is delegated unchanged to the backing device.
    unsafe fn copy(
        &self,
        destination: &mut train_station::runtime::AllocationHandle,
        source: &train_station::runtime::AllocationHandle,
        bytes: usize,
    ) -> Result<train_station::kernel::KernelOutcome, train_station::TensorError> {
        // SAFETY: the unchanged caller copy contract is delegated in full.
        unsafe { self.backing.copy(destination, source, bytes) }
    }

    fn supports_peer_copy(
        &self,
        _source: &train_station::runtime::AllocationHandle,
    ) -> Result<bool, train_station::TensorError> {
        Ok(false)
    }

    fn supports_fill(&self, dtype: &train_station::Dtype) -> bool {
        dtype == &train_station::F32_DTYPE
    }

    /// # Safety
    /// The `Device::fill` contract: the caller has exclusive destination access and retains it
    /// through last access.
    unsafe fn fill(
        &self,
        destination: &mut train_station::runtime::AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<train_station::kernel::KernelOutcome, train_station::TensorError> {
        assert_eq!(encoding.len(), 4);
        assert!(bytes <= destination.capacity() && bytes.is_multiple_of(4));
        self.fills.fetch_add(1, Ordering::SeqCst);

        if self.backing.0.fail.load(Ordering::SeqCst) {
            return Err(train_station::TensorError::new(
                ErrorKind::Execution,
                "controlled fill failure",
            ));
        }

        for offset in (0..bytes).step_by(4) {
            // SAFETY: backend-owned host memory, exclusive destination and
            // checked full-element extent. Encoding is initialized caller data.
            unsafe {
                destination
                    .address()
                    .add(offset)
                    .copy_from_nonoverlapping(encoding.as_ptr(), 4);
            }
        }

        Ok(train_station::kernel::KernelOutcome::Ready)
    }

    fn synchronize(&self) -> Result<(), train_station::TensorError> {
        self.backing.synchronize()
    }
}

#[test]
fn native_constants_allocate_on_destination_and_preserve_bits_without_staging() {
    let state = Arc::new(State::default());
    let fills = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let device = builder
        .register_device_backend(
            FOREIGN,
            FillDevice {
                backing: Fake(Arc::clone(&state)),
                fills: Arc::clone(&fills),
            },
        )
        .unwrap();

    let runtime = builder.default_device(device).build().unwrap();
    runtime.enter(|| {
        let first = Tensor::full(&[17], -0.0).unwrap();
        assert_eq!(first.device(), &device);
        assert_eq!(state.allocated.load(Ordering::SeqCst), 1);
        assert_eq!(fills.load(Ordering::SeqCst), 1);
        assert!(
            first
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == 0x80000000)
        );

        for bits in [0, 1, 0x7fc12345, 0x7f800000] {
            let value = Tensor::full(&[3], f32::from_bits(bits)).unwrap();
            assert!(
                value
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.to_bits() == bits)
            );
        }

        for value in [Tensor::zeros(&[3]).unwrap(), Tensor::ones(&[3]).unwrap()] {
            assert_eq!(value.device(), &device);
            assert_eq!(value.to_vec::<f32>().unwrap().len(), 3);
        }

        let before = fills.load(Ordering::SeqCst);
        let empty = Tensor::zeros(&[0, 3]).unwrap();
        assert_eq!(empty.device(), &device);
        assert_eq!(fills.load(Ordering::SeqCst), before);

        let cpu = Tensor::zeros_with(
            &[3],
            train_station::TensorOptions::default().with_device(*runtime.cpu_device().unwrap()),
        )
        .unwrap();
        assert_eq!(cpu.device(), runtime.cpu_device().unwrap());
        assert_eq!(fills.load(Ordering::SeqCst), before);

        state.fail.store(true, Ordering::SeqCst);
        assert_eq!(
            Tensor::full(&[3], 2.0).err().unwrap().kind(),
            ErrorKind::Execution
        );
    });
}

#[test]
fn unsupported_foreign_broadcast_gradient_fails_before_host_pointer_access() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    runtime.enter(|| {
        let source = Tensor::from_slice(&[2.0f32])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let expanded = source.expand(&[3]).unwrap();

        let error = expanded
            .backward_with(
                train_station::BackwardOptions::new()
                    .with_seed(Tensor::ones(&[3]).unwrap().to_device(&device).unwrap())
                    .with_retain(false),
            )
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().contains("broadcast gradient reduction"));
        assert!(source.grad().is_none());
    });
}

#[test]
fn unsupported_foreign_slice_gradient_fails_before_host_pointer_access() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    runtime.enter(|| {
        let source = Tensor::from_slice(&[2.0f32, 3.0])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let sliced = source.narrow(0, 1, 1).unwrap();

        let error = sliced
            .backward_with(
                train_station::BackwardOptions::new()
                    .with_seed(Tensor::ones(&[1]).unwrap().to_device(&device).unwrap())
                    .with_retain(false),
            )
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().contains("view scatter gradient"));
        assert!(source.grad().is_none());
    });
}
