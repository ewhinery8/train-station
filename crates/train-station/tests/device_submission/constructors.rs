//! Ready-constructor placement on a registered foreign backend: the default device or
//! `options.device` selects it, native F32 fill is used only where the backend declares it,
//! unsupported value fills are refused, supplied data uses one staged copy, and an
//! unregistered device is refused at the call. Failed fills and copies publish nothing
//! and leak no device storage.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::kernel::KernelOutcome;
use train_station::memory::AllocationRequest;
use train_station::runtime::{AllocationHandle, Device};
use train_station::{
    Bool, BuiltinCpuProvider, DeviceInstance, ErrorKind, F64_DTYPE, I64_DTYPE, Runtime, Tensor,
    TensorError, TensorOptions,
};

use super::support::{FOREIGN, Fake, State};

/// Fake storage with switchable native fill and failing copy or fill.
#[derive(Debug)]
struct Switch {
    backing: Fake,
    fill_f32: bool,
    fills: Arc<AtomicUsize>,
    copies: Arc<AtomicUsize>,
    fail_fill: Arc<AtomicBool>,
    fail_copy: Arc<AtomicBool>,
}

struct Probe {
    state: Arc<State>,
    fills: Arc<AtomicUsize>,
    copies: Arc<AtomicUsize>,
    fail_fill: Arc<AtomicBool>,
    fail_copy: Arc<AtomicBool>,
    runtime: Runtime,
    device: DeviceInstance,
}

impl Probe {
    fn new(fill_f32: bool, foreign_default: bool) -> Self {
        let state = Arc::new(State::default());
        let (fills, copies) = (Arc::default(), Arc::default());
        let (fail_fill, fail_copy) = (Arc::default(), Arc::default());

        let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
        let device = builder
            .register_device_backend(
                FOREIGN,
                Switch {
                    backing: Fake(Arc::clone(&state)),
                    fill_f32,
                    fills: Arc::clone(&fills),
                    copies: Arc::clone(&copies),
                    fail_fill: Arc::clone(&fail_fill),
                    fail_copy: Arc::clone(&fail_copy),
                },
            )
            .unwrap();

        let runtime = if foreign_default {
            builder.default_device(device)
        } else {
            builder
        }
        .build()
        .unwrap();

        Self {
            state,
            fills,
            copies,
            fail_fill,
            fail_copy,
            runtime,
            device,
        }
    }

    fn allocated(&self) -> usize {
        self.state.allocated.load(Ordering::SeqCst)
    }

    fn fills(&self) -> usize {
        self.fills.load(Ordering::SeqCst)
    }

    fn copies(&self) -> usize {
        self.copies.load(Ordering::SeqCst)
    }
}

#[test]
fn empty_allocates_on_the_exact_device_without_fill_or_copy_until_observed() {
    for native_fill in [false, true] {
        let probe = Probe::new(native_fill, true);
        probe.runtime.enter(|| {
            if !native_fill {
                assert_eq!(
                    Tensor::empty(&[17]).err().unwrap().kind(),
                    ErrorKind::Device
                );
                assert_eq!(probe.allocated(), 0);
                assert_eq!(probe.fills(), 0);
                assert_eq!(probe.copies(), 0);
                return;
            }

            let empty = Tensor::empty(&[17]).unwrap();
            let like = empty.empty_like().unwrap();
            assert_eq!(empty.device(), &probe.device);
            assert_eq!(like.device(), &probe.device);
            assert_eq!(probe.fills(), 0);
            assert_eq!(probe.copies(), 0);

            empty.eval().unwrap();
            assert_eq!(probe.fills(), usize::from(native_fill));
            assert_eq!(empty.to_vec::<f32>().unwrap(), [0.0; 17]);
            assert_eq!(like.to_vec::<f32>().unwrap(), [0.0; 17]);

            assert_eq!(
                Tensor::empty_with(&[2, 3], TensorOptions::new(&F64_DTYPE))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Device
            );
        });
    }
}

#[test]
fn failed_empty_initialization_publishes_no_ready_payload() {
    let probe = Probe::new(true, true);
    probe.runtime.enter(|| {
        let empty = Tensor::empty(&[3]).unwrap();
        probe.fail_fill.store(true, Ordering::SeqCst);
        assert_eq!(empty.eval().err().unwrap().kind(), ErrorKind::Execution);
        assert_eq!(
            empty.to_vec::<f32>().unwrap_err().kind(),
            ErrorKind::Execution
        );
    });
}

// SAFETY: allocation and copy delegate to the controlled backend; fill writes only the
// exclusive host-backed destination and returns terminal completion.
unsafe impl Device for Switch {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.backing.allocate(request)
    }

    /// # Safety
    /// The `Device::copy` contract is delegated unchanged to the backing device.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        self.copies.fetch_add(1, Ordering::SeqCst);

        if self.fail_copy.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "controlled copy failure",
            ));
        }

        // SAFETY: the unchanged caller copy contract is delegated in full.
        unsafe { self.backing.copy(destination, source, bytes) }
    }

    fn supports_peer_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(false)
    }

    fn supports_fill(&self, dtype: &train_station::Dtype) -> bool {
        self.fill_f32 && dtype == &train_station::F32_DTYPE
    }

    /// # Safety
    /// The `Device::fill` contract: the caller has exclusive destination access and retains it
    /// through last access.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        self.fills.fetch_add(1, Ordering::SeqCst);

        if self.fail_fill.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "controlled fill failure",
            ));
        }

        assert!(!encoding.is_empty());
        assert!(bytes <= destination.capacity() && bytes.is_multiple_of(encoding.len()));

        for offset in (0..bytes).step_by(encoding.len()) {
            // SAFETY: backend-owned host memory, exclusive destination and a capacity that
            // covers the checked whole-element prefix; encoding is initialized caller data.
            unsafe {
                destination
                    .address()
                    .add(offset)
                    .copy_from_nonoverlapping(encoding.as_ptr(), encoding.len());
            }
        }

        Ok(KernelOutcome::Ready)
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.backing.synchronize()
    }
}

#[test]
fn a_foreign_default_device_receives_every_iterator_entry_by_one_copy() {
    let probe = Probe::new(false, true);
    probe.runtime.enter(|| {
        let scalar = Tensor::scalar(-0.0f32).unwrap();
        let slice = Tensor::from_slice(&[1i64, i64::MIN, i64::MAX]).unwrap();
        let flags = Tensor::from_bool_slice(&[true, false]).unwrap();
        let wide = Tensor::from_iter([f64::from_bits(0x7ff8_0000_0000_1234); 6], &[2, 3]).unwrap();
        let heap = Tensor::from_iter([7u8, 9], &[1, 1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();

        for tensor in [&scalar, &slice, &flags, &wide, &heap] {
            assert_eq!(tensor.device(), &probe.device);
        }

        assert_eq!(
            probe.copies(),
            5,
            "one staged copy per entry point, submitted at the call"
        );

        assert_eq!(scalar.to_vec::<f32>().unwrap()[0].to_bits(), 0x8000_0000);
        assert_eq!(slice.to_vec::<i64>().unwrap(), [1, i64::MIN, i64::MAX]);
        assert_eq!(flags.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
        assert!(
            wide.to_vec::<f64>()
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == 0x7ff8_0000_0000_1234)
        );
        assert_eq!(heap.to_vec::<u8>().unwrap(), [7, 9]);
        assert_eq!(probe.fills(), 0);
    });
}

#[test]
fn an_empty_value_is_placed_without_native_fill() {
    let probe = Probe::new(true, true);
    probe.runtime.enter(|| {
        let empty = [
            Tensor::zeros(&[0, 4]).unwrap(),
            Tensor::from_slice::<f32>(&[]).unwrap(),
            Tensor::from_bool_slice(&[]).unwrap(),
            Tensor::from_iter(std::iter::empty::<i64>(), &[2, 0]).unwrap(),
        ];

        assert_eq!(
            Tensor::zeros_with(&[0], TensorOptions::new(&I64_DTYPE))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Device
        );

        for tensor in &empty {
            assert_eq!(tensor.device(), &probe.device);
            assert_eq!(tensor.numel(), 0);
        }

        assert_eq!(probe.fills(), 0);
        assert!(empty[3].to_vec::<i64>().unwrap().is_empty());
    });
}

#[test]
fn native_fill_is_f32_only_and_other_value_dtypes_are_refused() {
    let probe = Probe::new(true, true);
    probe.runtime.enter(|| {
        let native = [
            Tensor::zeros(&[3]).unwrap(),
            Tensor::ones(&[3]).unwrap(),
            Tensor::full(&[3], f32::NAN).unwrap(),
            Tensor::zeros_with(&[3], TensorOptions::default()).unwrap(),
        ];

        assert_eq!(probe.fills(), 4);

        for tensor in &native {
            assert_eq!(tensor.device(), &probe.device);
        }

        for dtype in [&F64_DTYPE, &I64_DTYPE] {
            assert_eq!(
                Tensor::zeros_with(&[3], TensorOptions::new(dtype))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Device
            );
        }

        assert_eq!(probe.fills(), 4);
        assert_eq!(probe.copies(), 0);
    });
}

#[test]
fn explicit_device_overrides_the_default_in_both_directions() {
    let foreign_default = Probe::new(true, true);
    foreign_default.runtime.enter(|| {
        let cpu = *foreign_default.runtime.cpu_device().unwrap();
        let before = (foreign_default.allocated(), foreign_default.fills());
        let host = Tensor::zeros_with(&[4], TensorOptions::default().with_device(cpu)).unwrap();

        assert_eq!(host.device(), &cpu);
        assert_eq!(
            (foreign_default.allocated(), foreign_default.fills()),
            before
        );

        let host_wide = TensorOptions::new(&I64_DTYPE).with_device(cpu);
        let host_wide = Tensor::zeros_with(&[4], host_wide).unwrap();
        assert_eq!(host_wide.device(), &cpu);
        assert_eq!(host_wide.to_vec::<i64>().unwrap(), [0; 4]);

        let again = TensorOptions::default().with_device(foreign_default.device);
        let again = Tensor::zeros_with(&[4], again).unwrap();
        assert_eq!(again.device(), &foreign_default.device);
        assert_eq!(foreign_default.fills(), before.1 + 1);
    });

    let cpu_default = Probe::new(true, false);
    cpu_default.runtime.enter(|| {
        let plain = Tensor::zeros(&[4]).unwrap();
        assert_eq!(plain.device(), cpu_default.runtime.cpu_device().unwrap());
        assert_eq!(cpu_default.fills(), 0);

        let device = cpu_default.device;
        let placed =
            Tensor::zeros_with(&[4], TensorOptions::default().with_device(device)).unwrap();
        assert_eq!(placed.device(), &device);
        assert_eq!(cpu_default.fills(), 1);

        let staged = TensorOptions::new(&F64_DTYPE).with_device(device);
        assert_eq!(
            Tensor::zeros_with(&[4], staged).err().unwrap().kind(),
            ErrorKind::Device
        );
        assert_eq!(cpu_default.fills(), 1);
    });
}

#[test]
fn an_unregistered_device_is_refused_at_the_call_without_device_storage() {
    let probe = Probe::new(true, true);
    let other = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let foreign = *other.cpu_device().unwrap();

    probe.runtime.enter(|| {
        let before = (probe.allocated(), probe.fills(), probe.copies());

        for dtype in [&train_station::F32_DTYPE, &I64_DTYPE, &F64_DTYPE] {
            let options = TensorOptions::new(dtype).with_device(foreign);
            let error = Tensor::zeros_with(&[3], options).map(|_| ()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Device);
        }

        assert_eq!((probe.allocated(), probe.fills(), probe.copies()), before);
    });
}

#[test]
fn a_failed_fill_publishes_nothing_and_the_backend_recovers() {
    let probe = Probe::new(true, true);
    probe.runtime.enter(|| {
        probe.fail_fill.store(true, Ordering::SeqCst);

        for _ in 0..4 {
            assert_eq!(
                Tensor::zeros(&[5]).map(|_| ()).unwrap_err().kind(),
                ErrorKind::Execution
            );
            assert_eq!(
                Tensor::full(&[5], 1.5).map(|_| ()).unwrap_err().kind(),
                ErrorKind::Execution
            );
        }

        // Eight failed constructions took one pooled block and returned it each time.
        assert_eq!(probe.allocated(), 1);
        assert_eq!(probe.runtime.memory_stats().requested_live_bytes(), 0);

        probe.fail_fill.store(false, Ordering::SeqCst);
        let value = Tensor::full(&[5], 1.5).unwrap();

        // The failed attempts' pooled block is reused, not leaked.
        assert_eq!(probe.allocated(), 1);
        assert_eq!(value.to_vec::<f32>().unwrap(), [1.5; 5]);

        drop(value);
        assert_eq!(probe.runtime.memory_stats().requested_live_bytes(), 0);
    });
}

#[test]
fn a_failed_copy_refuses_the_call_leaks_nothing_and_a_new_value_recovers() {
    let probe = Probe::new(false, true);
    probe.runtime.enter(|| {
        probe.fail_copy.store(true, Ordering::SeqCst);

        for _ in 0..4 {
            let kinds = [
                Tensor::from_slice(&[1.0f32, 2.0])
                    .map(|_| ())
                    .unwrap_err()
                    .kind(),
                Tensor::scalar(1i64).map(|_| ()).unwrap_err().kind(),
                Tensor::from_iter([0.0f64; 3], &[3])
                    .map(|_| ())
                    .unwrap_err()
                    .kind(),
            ];
            assert_eq!(kinds, [ErrorKind::Execution; 3]);
        }

        assert_eq!(probe.runtime.memory_stats().requested_live_bytes(), 0);

        probe.fail_copy.store(false, Ordering::SeqCst);
        let recovered = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        assert_eq!(recovered.to_vec::<f32>().unwrap(), [1.0, 2.0]);

        drop(recovered);
        assert_eq!(probe.runtime.memory_stats().requested_live_bytes(), 0);
    });
}
