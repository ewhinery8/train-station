//! Native partial-launch and ownership probes for the unsafe completion boundary.
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use crate::kernel::KernelOutcome;
use crate::memory::AllocationRequest;
use crate::runtime::{AllocationHandle, Device, MemoryKind, Submission};
use crate::{BuiltinCpuProvider, DeviceInstance, Runtime, Tensor, TensorError, TensorOptions};

use super::{Context, KernelEntry, RECORD_FAILURE, TERMINAL_FAILURE, ffi};
use crate::cuda::memory::Backend;

/// A runtime over one fresh context, with independent backing-owner and native-free counts.
struct Fixture {
    context: Arc<Context>,
    backend: Arc<Backend>,
    device: DeviceInstance,
    runtime: Runtime,
    observed: Arc<Observed>,
}

impl Fixture {
    fn new(label: &'static str) -> Self {
        let context = Context::new(0, label).unwrap();
        let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
        let backend = Arc::new(Backend::new(Arc::clone(&context)));
        let observed = Arc::new(Observed {
            backend: Arc::clone(&backend),
            token: OnceLock::new(),
        });

        let device = builder
            .register_shared_device_backend(
                context.identity,
                Arc::clone(&observed) as Arc<dyn Device>,
            )
            .unwrap();
        backend.bind(device);

        Self {
            context,
            backend,
            device,
            runtime: builder.build().unwrap(),
            observed,
        }
    }

    fn allocate(&self, kind: MemoryKind) -> AllocationHandle {
        self.backend
            .allocate(&AllocationRequest {
                bytes: 1 << 16,
                alignment: 64,
                device: self.device,
                kind,
            })
            .unwrap()
    }

    /// Context owners: the fixture, its backend, and every live backing and flight.
    fn owners(&self) -> usize {
        Arc::strong_count(&self.context)
    }

    fn releases(&self) -> usize {
        self.context.releases.load(Ordering::SeqCst)
    }
}

/// Retains the provider token independently of core's operand-owning wrapper.
#[derive(Debug)]
struct Observed {
    backend: Arc<Backend>,
    token: OnceLock<Submission>,
}

impl Observed {
    fn record(&self, outcome: KernelOutcome) -> KernelOutcome {
        if let KernelOutcome::Submitted(token) = &outcome {
            self.token.set(token.clone()).unwrap();
        }
        outcome
    }
}

// SAFETY: all allocation and access contracts delegate unchanged to the CUDA backend.
unsafe impl Device for Observed {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.backend.allocate(request)
    }

    fn supports_fill(&self, dtype: &crate::Dtype) -> bool {
        self.backend.supports_fill(dtype)
    }

    /// # Safety
    /// The caller grants exclusive destination access and retains it through last access.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: delegates the caller's unchanged fill contract.
        unsafe { self.backend.fill(destination, encoding, bytes) }
            .map(|outcome| self.record(outcome))
    }

    /// # Safety
    /// The caller grants initialized input, exclusive output and ownership through last access.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: delegates the caller's unchanged copy contract.
        unsafe { self.backend.copy(destination, source, bytes) }.map(|outcome| self.record(outcome))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.backend.synchronize()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Work {
    Fill,
    Copy,
}

#[test]
fn launched_work_drains_before_host_failure_returns() {
    let fixture = Fixture::new("partial-launch");
    let allocation = fixture.allocate(MemoryKind::Device);
    let _current = fixture.context.enter().unwrap();

    let mut probe = std::ptr::null_mut();
    // SAFETY: the current live context owns this separately retained probe event.
    assert_eq!(unsafe { ffi::cuEventCreate(&mut probe, 2) }, 0);

    let mut launched = false;
    let result: Result<(), crate::TensorError> = (|| {
        let mut address = allocation.address() as u64;
        let mut bits = 0x3f800000u32;
        let mut count = (allocation.capacity() / 4) as u64;

        let mut flight = fixture.context.launch(fixture.device)?;
        flight.retire(allocation.clone());
        assert_eq!(fixture.releases(), 0);

        flight.kernel(
            (KernelEntry::Fill, [count.div_ceil(256) as u32, 1], [256, 1]),
            &mut [
                (&mut address as *mut u64).cast(),
                (&mut bits as *mut u32).cast(),
                (&mut count as *mut u64).cast(),
            ],
        )?;

        // SAFETY: this event follows actual device work on the owned stream;
        // it remains alive outside the deliberately unrecorded flight.
        assert_eq!(unsafe { ffi::cuEventRecord(probe, flight.stream()) }, 0);

        launched = true;
        RECORD_FAILURE.with(|injected| injected.set(true));
        flight.submit().map(|_| ())
    })();

    assert!(result.is_err());
    assert!(launched, "a failed launch is not partial-launch coverage");
    assert_eq!(fixture.releases(), 0);

    // Keep the allocation alive so a synchronizing native free cannot hide a missing drain.
    // SAFETY: nonblocking query observes completion without itself waiting.
    assert_eq!(unsafe { ffi::cuEventQuery(probe) }, 0);
    // SAFETY: the probe was observed complete and is uniquely owned here.
    assert_eq!(unsafe { ffi::cuEventDestroy_v2(probe) }, 0);

    drop(allocation);
    assert_eq!(fixture.releases(), 1);
}

#[test]
fn submission_retains_backing_module_and_context() {
    let context = Context::new(0, "last-reader").unwrap();
    let weak = std::sync::Arc::downgrade(&context);

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let backend = std::sync::Arc::new(crate::cuda::memory::Backend::new(std::sync::Arc::clone(
        &context,
    )));

    let device = builder
        .register_shared_device_backend(
            context.identity,
            std::sync::Arc::clone(&backend) as std::sync::Arc<dyn Device>,
        )
        .unwrap();
    backend.bind(device);

    let runtime = builder.build().unwrap();

    let mut allocation = backend
        .allocate(&AllocationRequest {
            bytes: 1 << 20,
            alignment: 64,
            device,
            kind: MemoryKind::Device,
        })
        .unwrap();
    let bytes = allocation.capacity();

    // SAFETY: exclusive uninitialized dense F32 destination, kept independently
    // by the returned provider submission until its last-access event.
    let outcome = unsafe { backend.fill(&mut allocation, &1.0f32.to_ne_bytes(), bytes) }.unwrap();

    drop((context, allocation, backend, runtime));
    assert!(weak.upgrade().is_some());
    drop(outcome);
    assert!(weak.upgrade().is_none());
}

/// Successful and terminal-failed copy and fill retire their data leases at the first
/// terminal wait, while a token clone, the provider flight and its context stay alive.
#[test]
fn terminal_completion_retires_copy_and_fill_leases() {
    for (work, failure) in [
        (Work::Fill, false),
        (Work::Fill, true),
        (Work::Copy, false),
        (Work::Copy, true),
    ] {
        let fixture = Fixture::new("terminal-retirement");
        let idle = fixture.owners();
        let mut destination = fixture.allocate(MemoryKind::Device);
        let source = matches!(work, Work::Copy).then(|| fixture.allocate(MemoryKind::PinnedHost));
        let backings = 1 + usize::from(source.is_some());
        let bytes = destination.capacity();

        if let Some(source) = &source {
            // SAFETY: fresh pinned backing is exclusive and has exactly `bytes` writable bytes.
            unsafe { source.address().write_bytes(0x5a, bytes) };
        }

        assert_eq!(fixture.owners(), idle + backings, "{work:?} {failure}");

        // SAFETY: exclusive destination and, for a copy, a pinned source of equal capacity;
        // the pinned input is initialized and the submission keeps both through last access.
        let outcome = unsafe {
            match &source {
                None => fixture
                    .backend
                    .fill(&mut destination, &1.0f32.to_ne_bytes(), bytes),
                Some(source) => fixture.backend.copy(&mut destination, source, bytes),
            }
        }
        .unwrap();
        let KernelOutcome::Submitted(token) = outcome else {
            panic!("{work:?} must submit native work");
        };
        let diagnostic = token.clone();

        // The provider flight owns one context reference until its completion drops.
        assert_eq!(fixture.owners(), idle + backings + 1, "{work:?} {failure}");

        // Caller handles drop first: only the submission's leases keep the backing.
        drop((destination, source));
        assert_eq!(fixture.owners(), idle + backings + 1, "{work:?} {failure}");

        TERMINAL_FAILURE.with(|injected| injected.set(failure));
        let verdict = token.wait();
        assert_eq!(verdict.is_err(), failure, "{work:?} {failure}");

        // Last access is established: both backings are physically released although the
        // waited token, its clone and the flight's context reference remain.
        assert_eq!(fixture.owners(), idle + 1, "{work:?} {failure}");
        assert_eq!(fixture.releases(), backings, "{work:?} {failure}");

        // The retained clone keeps the first verdict and does not wait again.
        let repeated = diagnostic.wait();
        assert_eq!(
            repeated.as_ref().err().map(|error| error.message()),
            verdict.as_ref().err().map(|error| error.message()),
            "{work:?} {failure}"
        );
        assert!(diagnostic.is_complete());

        drop((token, diagnostic));
        assert_eq!(fixture.owners(), idle, "{work:?} {failure}");
        assert_eq!(fixture.releases(), backings, "{work:?} {failure}");
    }
}

#[test]
fn waited_copy_and_fill_tokens_allow_tensor_drop_and_trim() {
    for work in [Work::Fill, Work::Copy] {
        for failure in [false, true] {
            let fixture = Fixture::new("tensor-trim");
            fixture.runtime.enter(|| {
                let options = TensorOptions::default().with_device(fixture.device);
                TERMINAL_FAILURE.with(|injected| injected.set(failure));

                let result = match work {
                    Work::Fill => Tensor::full_with(&[16_384], 1.0f32, options),
                    Work::Copy => Tensor::from_iter([1.0f32; 16_384], &[16_384])
                        .unwrap()
                        .to_device(&fixture.device),
                };

                let token = fixture.observed.token.get().unwrap().clone();
                let diagnostic = token.clone();
                let output = result.ok();

                // Fill waits during construction; copy waits when the tensor is observed.
                if let Some(output) = &output {
                    assert_eq!(output.eval().is_err(), failure, "{work:?} {failure}");
                } else {
                    assert!(failure && work == Work::Fill);
                }

                let verdict = token.wait();
                assert_eq!(verdict.is_err(), failure, "{work:?} {failure}");

                drop(output);

                // The provider flight and both tokens remain alive across physical eviction.
                fixture.runtime.trim_memory();
                let expected = if work == Work::Copy { 2 } else { 1 };
                assert_eq!(fixture.releases(), expected, "{work:?} {failure}");

                assert_eq!(
                    diagnostic
                        .wait()
                        .as_ref()
                        .err()
                        .map(|error| error.message()),
                    verdict.as_ref().err().map(|error| error.message()),
                );

                drop((token, diagnostic));
                assert_eq!(fixture.releases(), expected, "{work:?} {failure}");
            });
        }
    }
}

#[test]
fn native_fill_preserves_spare_capacity_and_rejects_invalid_spans() {
    let fixture = Fixture::new("logical-fill");
    let capacity = 4097;

    let request = AllocationRequest {
        bytes: capacity,
        alignment: 64,
        device: fixture.device,
        kind: MemoryKind::Device,
    };

    let mut destination = fixture.backend.allocate(&request).unwrap();
    let mut staging = fixture
        .backend
        .allocate(&AllocationRequest {
            kind: MemoryKind::PinnedHost,
            ..request
        })
        .unwrap();

    let encoding = f32::from_bits(0x7fc12345).to_ne_bytes();
    for bytes in [0, 4, 68, 4096] {
        // SAFETY: exclusive pinned backing, all earlier accesses have been joined.
        unsafe { staging.address().write_bytes(0x5a, capacity) };

        // SAFETY: both allocations cover capacity; initialized pinned input and exclusive
        // device output survive the joined upload. The fill receives a whole-F32 prefix.
        unsafe {
            fixture
                .backend
                .copy(&mut destination, &staging, capacity)
                .unwrap()
                .wait()
                .unwrap();
            fixture
                .backend
                .fill(&mut destination, &encoding, bytes)
                .unwrap()
                .wait()
                .unwrap();
        }

        for (encoding, bytes) in [
            (&encoding[..], capacity + 3),
            (&encoding[..], capacity - 2),
            (&[][..], 0),
            (&encoding[..3], 3),
        ] {
            // SAFETY: exclusive live destination; malformed metadata must be refused
            // before any access. A wrongly accepted outcome is joined before assertion.
            let result = unsafe { fixture.backend.fill(&mut destination, encoding, bytes) };
            assert!(result.and_then(KernelOutcome::wait).is_err());
        }

        // SAFETY: all device bytes were initialized by upload; exclusive pinned output
        // survives the joined download, after which host observation is legal.
        unsafe {
            fixture
                .backend
                .copy(&mut staging, &destination, capacity)
                .unwrap()
                .wait()
                .unwrap();
        }

        // SAFETY: the joined download initialized every byte of this live pinned allocation.
        let observed = unsafe { std::slice::from_raw_parts(staging.address(), capacity) };
        for (index, &byte) in observed.iter().enumerate() {
            let expected = if index < bytes {
                encoding[index % 4]
            } else {
                0x5a
            };
            assert_eq!(byte, expected, "logical extent {bytes}, byte {index}");
        }
    }
}
