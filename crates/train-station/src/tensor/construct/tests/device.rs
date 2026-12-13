//! Logical fill spans are independent of rounded device allocation capacity.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::dtype::{DtypeIdentity, DtypeSpec};
use crate::kernel::KernelOutcome;
use crate::memory::{Allocation, AllocationRequest};
use crate::runtime::{
    AllocationHandle, Completion, Device, DeviceIdentity, DeviceMemory, EventId, MemoryDomain,
    StreamId, Submission, SubmissionResources,
};
use crate::{
    BuiltinCpuProvider, DeviceInstance, Dtype, Element, ErrorKind, F32_DTYPE, Runtime, Tensor,
    TensorError, TensorOptions, U8_DTYPE,
};

const SENTINEL: u8 = 0xcd;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct EncodedThreeBytes([u8; 3]);

// SAFETY: every three-byte encoding is valid, with alignment/stride 1/3 and no destructor.
// The stable descriptor defines a nonzero bit pattern as typed numeric zero.
unsafe impl Element for EncodedThreeBytes {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "encoded-three-bytes",
                    version: "1.0.0",
                },
                width: 3,
                alignment: 1,
                element_stride: 3,
                caps: U8_DTYPE.caps(),
                zero: &[0x12, 0x34, 0x56],
            })
            .unwrap()
        })
    }
}

struct Backing(Allocation);

// SAFETY: Allocation owns stable host backing and the original deallocator;
// only this mock's unsafe device methods access the opaque address.
unsafe impl DeviceMemory for Backing {
    fn address(&self) -> *mut u8 {
        self.0.as_ptr().cast_mut()
    }
}

struct Finished(bool);

// SAFETY: all mock writes finish synchronously, including in the failure case.
unsafe impl Completion for Finished {
    fn wait(&self) -> Result<(), TensorError> {
        if self.0 {
            Err(TensorError::execution("controlled fill failure"))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        true
    }
}

#[derive(Debug, Default)]
pub(in super::super) struct Backend {
    pub(in super::super) fills: AtomicUsize,
    pub(in super::super) copies: AtomicUsize,
    pub(in super::super) allocations: AtomicUsize,
    pub(in super::super) disable_fill: AtomicBool,
    pub(in super::super) fail_copy: AtomicBool,
    bytes: AtomicUsize,
    capacity: AtomicUsize,
    tail_intact: AtomicBool,
    fail: AtomicBool,
    submitted: bool,
}

impl Backend {
    pub(in super::super) fn runtime(submitted: bool) -> (Runtime, DeviceInstance, Arc<Self>) {
        let backend = Arc::new(Self {
            submitted,
            ..Self::default()
        });

        let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
        builder
            .register_dtype(*EncodedThreeBytes::descriptor())
            .unwrap();
        let device = builder
            .register_shared_device_backend(
                DeviceIdentity::new("logical-fill", "1.0.0", "sentinel")
                    .with_memory_domain(MemoryDomain::Device),
                Arc::clone(&backend) as Arc<dyn Device>,
            )
            .unwrap();

        (
            builder.default_device(device).build().unwrap(),
            device,
            backend,
        )
    }
}

// SAFETY: opaque mock allocations are host-backed; copies and fills finish all
// accesses synchronously. Submitted outcomes retain independent backing owners.
unsafe impl Device for Backend {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.allocations.fetch_add(1, Ordering::SeqCst);
        let mut allocation =
            Allocation::allocate_host(request.bytes, request.alignment, request.device)?;

        // SAFETY: fresh exclusive backing covers the full requested capacity.
        unsafe { allocation.as_mut_ptr().write_bytes(SENTINEL, request.bytes) };

        // SAFETY: the owned allocation satisfies the exact request and deallocates independently.
        Ok(unsafe { AllocationHandle::new(*request, Backing(allocation)) })
    }

    /// # Safety
    /// The caller grants initialized source and exclusive destination access.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        assert!(bytes <= destination.capacity() && bytes <= source.capacity());
        self.copies.fetch_add(1, Ordering::SeqCst);

        if self.fail_copy.load(Ordering::SeqCst) {
            return Err(TensorError::execution("controlled upload failure"));
        }

        // SAFETY: the caller grants initialized source and exclusive destination;
        // both checked allocations are host-accessible mock or pinned backing.
        unsafe { std::ptr::copy_nonoverlapping(source.address(), destination.address(), bytes) };
        Ok(KernelOutcome::Ready)
    }

    fn supports_fill(&self, dtype: &Dtype) -> bool {
        !self.disable_fill.load(Ordering::SeqCst)
            && (dtype == EncodedThreeBytes::descriptor() || dtype == &F32_DTYPE)
    }

    /// # Safety
    /// The caller grants exclusive destination access for an accepted dense encoding.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        assert!(!encoding.is_empty());
        assert!(bytes <= destination.capacity() && bytes.is_multiple_of(encoding.len()));

        self.fills.fetch_add(1, Ordering::SeqCst);
        self.bytes.store(bytes, Ordering::SeqCst);
        self.capacity
            .store(destination.capacity(), Ordering::SeqCst);

        for offset in (0..bytes).step_by(encoding.len()) {
            // SAFETY: checked whole-element prefix, exclusive host-backed mock allocation.
            unsafe {
                destination
                    .address()
                    .add(offset)
                    .copy_from_nonoverlapping(encoding.as_ptr(), encoding.len());
            }
        }

        // SAFETY: the entire mock allocation was sentinel-initialized at allocation;
        // no write or access remains pending while inspecting its spare capacity.
        let tail = unsafe {
            std::slice::from_raw_parts(
                destination.address().add(bytes),
                destination.capacity() - bytes,
            )
        };

        self.tail_intact
            .store(tail.iter().all(|&byte| byte == SENTINEL), Ordering::SeqCst);

        let completion = Finished(self.fail.load(Ordering::SeqCst));
        if !self.submitted {
            completion.wait()?;
            return Ok(KernelOutcome::Ready);
        }

        let mut resources = SubmissionResources::new();
        resources.retain(destination.clone());
        // SAFETY: no mock access remains; the terminal verdict precedes publication.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(destination.device(), 0), 1),
                completion,
                resources,
            )
        }))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

#[test]
fn native_fill_uses_logical_bytes_and_preserves_spare_capacity() {
    for submitted in [false, true] {
        let (runtime, device, backend) = Backend::runtime(submitted);
        runtime.enter(|| {
            for shape in [&[1365][..], &[][..], &[0, 1365][..]] {
                let before = backend.fills.load(Ordering::SeqCst);
                let output = Tensor::zeros_with(
                    shape,
                    TensorOptions::new(EncodedThreeBytes::descriptor()).with_device(device),
                )
                .unwrap();
                assert_eq!(output.device(), &device);
                assert_eq!(backend.copies.load(Ordering::SeqCst), 0);
                assert_eq!(
                    backend.fills.load(Ordering::SeqCst) - before,
                    usize::from(output.numel() != 0)
                );

                if output.numel() != 0 {
                    assert_eq!(backend.bytes.load(Ordering::SeqCst), output.numel() * 3);
                    assert!(backend.tail_intact.load(Ordering::SeqCst));
                    if output.numel() == 1365 {
                        assert_eq!(backend.capacity.load(Ordering::SeqCst), 4096);
                    }
                }

                assert_eq!(
                    output.to_vec::<EncodedThreeBytes>().unwrap(),
                    vec![EncodedThreeBytes([0x12, 0x34, 0x56]); output.numel()]
                );

                backend.copies.store(0, Ordering::SeqCst);
            }
            for shape in [&[][..], &[0][..], &[17][..]] {
                let before = backend.fills.load(Ordering::SeqCst);
                let output = Tensor::full(shape, -0.0).unwrap();
                assert_eq!(output.device(), &device);
                assert_eq!(backend.copies.load(Ordering::SeqCst), 0);
                assert_eq!(
                    backend.fills.load(Ordering::SeqCst) - before,
                    usize::from(output.numel() != 0)
                );

                if output.numel() != 0 {
                    assert_eq!(backend.bytes.load(Ordering::SeqCst), output.numel() * 4);
                    assert!(backend.tail_intact.load(Ordering::SeqCst));
                }

                assert!(
                    output
                        .to_vec::<f32>()
                        .unwrap()
                        .iter()
                        .all(|value| value.to_bits() == (-0.0f32).to_bits())
                );

                backend.copies.store(0, Ordering::SeqCst);
            }
        });
    }
}

#[test]
fn empty_device_initialization_fills_only_the_logical_span() {
    for submitted in [false, true] {
        let (runtime, device, backend) = Backend::runtime(submitted);
        runtime.enter(|| {
            let output = Tensor::empty_with(
                &[1365],
                TensorOptions::new(EncodedThreeBytes::descriptor()).with_device(device),
            )
            .unwrap();

            assert_eq!(backend.fills.load(Ordering::SeqCst), 0);

            output.eval().unwrap();
            assert_eq!(backend.fills.load(Ordering::SeqCst), 1);

            assert_eq!(backend.copies.load(Ordering::SeqCst), 0);
            assert_eq!(backend.bytes.load(Ordering::SeqCst), 4095);
            assert_eq!(backend.capacity.load(Ordering::SeqCst), 4096);
            assert!(backend.tail_intact.load(Ordering::SeqCst));
            assert_eq!(
                output.to_vec::<EncodedThreeBytes>().unwrap(),
                vec![EncodedThreeBytes([0x12, 0x34, 0x56]); 1365]
            );
        });
    }
}

#[test]
fn failed_logical_fill_publishes_nothing_and_recovers_after_terminal_completion() {
    for submitted in [false, true] {
        let (runtime, device, backend) = Backend::runtime(submitted);
        runtime.enter(|| {
            let options = TensorOptions::new(EncodedThreeBytes::descriptor()).with_device(device);

            backend.fail.store(true, Ordering::SeqCst);

            for _ in 0..2 {
                let error = Tensor::zeros_with(&[1365], options).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Execution);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
                assert!(backend.tail_intact.load(Ordering::SeqCst));
            }

            backend.fail.store(false, Ordering::SeqCst);
            let output = Tensor::zeros_with(&[1365], options).unwrap();
            assert_eq!(backend.bytes.load(Ordering::SeqCst), 4095);
            assert_eq!(backend.capacity.load(Ordering::SeqCst), 4096);
            assert_eq!(
                output.to_vec::<EncodedThreeBytes>().unwrap(),
                vec![EncodedThreeBytes([0x12, 0x34, 0x56]); 1365]
            );

            drop(output);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        });
    }
}
