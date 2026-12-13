//! Public tensor formatting and scalar observation contracts.

use std::cell::UnsafeCell;
use std::mem::size_of;

use train_station::kernel::KernelOutcome;
use train_station::memory::AllocationRequest;
use train_station::runtime::{
    AllocationHandle, Device, DeviceIdentity, DeviceMemory, MemoryDomain,
};
use train_station::{
    Bf16, Bool, BuiltinCpuProvider, C64, C128, Dtype, Element, ErrorKind, F16, Runtime, Tensor,
    TensorError, TensorOptions,
};

#[test]
fn rank_zero_formats_values_metadata_and_gradient_state() {
    #[derive(Debug)]
    struct Model {
        loss: Tensor,
    }

    let model = Model {
        loss: Tensor::scalar(2.5f32).unwrap().requires_grad(true).unwrap(),
    };
    let debug = format!("{model:?}");
    assert_eq!(
        debug,
        "Model { loss: tensor(2.5, shape=[], dtype=f32, device=cpu, requires_grad=true, \
         is_leaf=true) }"
    );

    assert_eq!(
        model.loss.to_string(),
        "tensor(2.5, dtype=f32, requires_grad=true)"
    );
    assert_eq!(format!("{:#}", model.loss), model.loss.to_string());

    let error = Tensor::from_iter([1.0f32], &[2]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn values_nest_by_shape_and_large_tensors_are_summarized() {
    let matrix = Tensor::from_iter(0i32..6, &[2, 3]).unwrap();
    assert_eq!(
        matrix.to_string(),
        "tensor([[0, 1, 2], [3, 4, 5]], dtype=i32)"
    );

    let empty = Tensor::from_iter(std::iter::empty::<f32>(), &[0, 3]).unwrap();
    assert_eq!(empty.to_string(), "tensor([], shape=[0, 3], dtype=f32)");
    assert!(format!("{empty:?}").starts_with("tensor([], shape=[0, 3], dtype=f32"));

    let boundary = Tensor::from_iter(0i32..1000, &[1000]).unwrap();
    assert!(boundary.to_string().contains("997, 998, 999], dtype=i32)"));

    let large = Tensor::from_iter(0i32..1001, &[1001]).unwrap();
    assert_eq!(
        large.to_string(),
        "tensor([0, 1, 2, ..., 998, 999, 1000], dtype=i32)"
    );

    // Logical size need not fit a native result Vec; formatting reads only six values.
    let length = isize::MAX as usize / size_of::<f32>() + 1;
    let expanded = Tensor::scalar(7.0f32).unwrap().expand(&[length]).unwrap();
    assert_eq!(
        expanded.to_string(),
        "tensor([7.0, 7.0, 7.0, ..., 7.0, 7.0, 7.0], dtype=f32)"
    );
}

#[test]
fn strided_values_and_summaries_follow_logical_order() {
    let matrix = Tensor::from_iter(0i32..6, &[2, 3]).unwrap();
    let transpose = matrix.transpose(0, 1).unwrap();
    assert_eq!(
        transpose.to_string(),
        "tensor([[0, 3], [1, 4], [2, 5]], dtype=i32)"
    );

    let large = Tensor::from_iter(0i32..2000, &[40, 50]).unwrap();
    let display = large.transpose(0, 1).unwrap().to_string();
    assert!(
        display.starts_with("tensor([[0, 50, 100, ..., 1850, 1900, 1950], [1, 51, 101, "),
        "{display}"
    );
    assert!(
        display.contains("[2, 52, 102, ..., 1852, 1902, 1952], ..., [47, 97, 147, "),
        "{display}"
    );
    assert!(
        display.ends_with("[49, 99, 149, ..., 1899, 1949, 1999]], dtype=i32)"),
        "{display}"
    );
}

fn assert_native_observation<T: Element + PartialEq + std::fmt::Debug>(value: T, expected: &str) {
    let tensor = Tensor::scalar(value).unwrap();
    assert_eq!(tensor.item::<T>().unwrap(), value);
    let debug = format!("{tensor:?}");
    assert!(
        debug.starts_with(&format!("tensor({expected}, shape=[]")),
        "{debug}"
    );
    assert_eq!(
        tensor.to_string(),
        format!("tensor({expected}, dtype={})", tensor.dtype().name())
    );
}

#[test]
fn every_builtin_dtype_has_readable_values_and_exact_items() {
    assert_native_observation(Bool::from_bool(true), "true");
    assert_native_observation(Bool::from_bool(false), "false");
    assert_native_observation(F16::from_f32(1.5), "1.5");
    assert_native_observation(F16::from_f32(0.1), "0.1");
    assert_native_observation(Bf16::from_f32(-2.5), "-2.5");
    assert_native_observation(Bf16::from_f32(0.3), "0.3");
    assert_native_observation(3.25f32, "3.25");
    assert_native_observation(1.0f32, "1.0");
    assert_native_observation(-4.5f64, "-4.5");
    assert_native_observation(0.1f64, "0.1");
    assert_native_observation(-8i8, "-8");
    assert_native_observation(-16i16, "-16");
    assert_native_observation(-32i32, "-32");
    assert_native_observation(i64::MIN, "-9223372036854775808");
    assert_native_observation(i128::MIN, "-170141183460469231731687303715884105728");
    assert_native_observation(8u8, "8");
    assert_native_observation(16u16, "16");
    assert_native_observation(32u32, "32");
    assert_native_observation(u64::MAX, "18446744073709551615");
    assert_native_observation(u128::MAX, "340282366920938463463374607431768211455");
    assert_native_observation(C64::new(1.0, -2.0), "1.0-2.0j");
    assert_native_observation(C128::new(3.0, 4.0), "3.0+4.0j");

    let precise = Tensor::from_slice(&[1.0f32, 2.0 / 3.0]).unwrap();
    assert_eq!(format!("{precise:.3}"), "tensor([1.000, 0.667], dtype=f32)");
}

#[test]
fn formatting_realizes_pending_host_values_like_an_observation() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let pending = Tensor::scalar(3.0f32).unwrap().square().unwrap();
        let uninitialized = Tensor::empty(&[4]).unwrap();
        assert_eq!(pending.to_string(), "tensor(9.0, dtype=f32)");
        assert_eq!(
            format!("{uninitialized:?}"),
            "tensor([0.0, 0.0, 0.0, 0.0], shape=[4], dtype=f32, device=cpu, \
             requires_grad=false, is_leaf=true)"
        );
        assert_eq!(pending.item::<f32>().unwrap(), 9.0);

        // A content failure prints its kind and is still returned to the next observation.
        let dividend = Tensor::from_slice(&[1i32]).unwrap();
        let failed = dividend
            .div_floor(&Tensor::from_slice(&[0i32]).unwrap())
            .expect("content failure is deferred");
        assert_eq!(failed.to_string(), "tensor(<error: execution>, dtype=i32)");
        assert_eq!(
            failed.to_vec::<i32>().unwrap_err().kind(),
            ErrorKind::Execution
        );
    });
}

#[test]
fn item_accepts_singleton_shapes_and_offset_views_and_preserves_float_bits() {
    let scalar = Tensor::scalar(2.5f32).unwrap();
    assert_eq!(scalar.item::<f32>().unwrap(), 2.5);
    assert_eq!(scalar.reshape(&[1, 1]).unwrap().item::<f32>().unwrap(), 2.5);

    let source = Tensor::from_slice(&[1.0f32, -0.0, 3.0]).unwrap();
    let selected = source.select(0, 1).unwrap();
    assert_eq!(
        selected.item::<f32>().unwrap().to_bits(),
        (-0.0f32).to_bits()
    );

    let nan = f64::from_bits(0x7ff8_0000_0000_0035);
    assert_eq!(
        Tensor::scalar(nan)
            .unwrap()
            .item::<f64>()
            .unwrap()
            .to_bits(),
        nan.to_bits()
    );
}

#[test]
fn item_rejects_non_singletons_and_wrong_dtypes_before_realization() {
    for tensor in [Tensor::zeros(&[0]).unwrap(), Tensor::ones(&[2]).unwrap()] {
        assert_eq!(tensor.item::<f32>().unwrap_err().kind(), ErrorKind::Shape);
    }

    let runtime = train_station::default_runtime().unwrap();
    let pending = Tensor::scalar(2.0f32).unwrap().square().unwrap();
    let before = runtime.memory_stats();
    assert_eq!(pending.item::<f64>().unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(runtime.memory_stats(), before, "no realization");
    assert_eq!(pending.item::<f32>().unwrap(), 4.0);
}

#[repr(align(4096))]
struct DeviceBytes(UnsafeCell<[u8; 4096]>);

struct Backing(Box<DeviceBytes>);

// SAFETY: access is through Device's exclusive destination/read-only source
// contract; sharing the owner never grants concurrent writes to its bytes.
unsafe impl Sync for Backing {}

// SAFETY: the Box owns initialized, immovable, 4096-aligned storage; this fixture
// accepts only requests fitting that capacity/alignment. UnsafeCell permits
// mutation through the address when a kernel owns exclusive destination access.
unsafe impl DeviceMemory for Backing {
    fn address(&self) -> *mut u8 {
        self.0.0.get().cast::<u8>()
    }
}

#[derive(Debug)]
struct MetadataDevice;

// SAFETY: allocations are independent aligned owners, and the backend rejects
// all copy/synchronization work without starting any access. Fill writes only
// exclusive destination storage and completes synchronously.
unsafe impl Device for MetadataDevice {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        if request.bytes() > 4096 || request.alignment() > 4096 {
            return Err(TensorError::new(
                ErrorKind::Allocation,
                "metadata fixture capacity exceeded",
            ));
        }

        // SAFETY: the checked request fits the stable aligned owned backing.
        Ok(unsafe {
            AllocationHandle::new(
                *request,
                Backing(Box::new(DeviceBytes(UnsafeCell::new([0; 4096])))),
            )
        })
    }

    /// # Safety
    /// No access is started; the caller retains both handles under the Device contract.
    unsafe fn copy(
        &self,
        _destination: &mut AllocationHandle,
        _source: &AllocationHandle,
        _bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        Err(TensorError::new(
            ErrorKind::Device,
            "metadata fixture refuses copies",
        ))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Err(TensorError::new(
            ErrorKind::Device,
            "metadata fixture refuses synchronization",
        ))
    }

    fn supports_fill(&self, dtype: &Dtype) -> bool {
        dtype == f32::descriptor()
    }

    /// # Safety
    /// The caller grants exclusive destination access through this synchronous fill.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        if encoding.len() != size_of::<f32>()
            || bytes > destination.capacity()
            || !bytes.is_multiple_of(encoding.len())
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "metadata fixture requires F32 fill",
            ));
        }

        // SAFETY: the handle owns this checked initialized prefix through UnsafeCell;
        // the caller grants exclusive access until this synchronous fill returns.
        let destination_bytes =
            unsafe { std::slice::from_raw_parts_mut(destination.address(), bytes) };
        for element in destination_bytes.chunks_exact_mut(encoding.len()) {
            element.copy_from_slice(encoding);
        }
        Ok(KernelOutcome::Ready)
    }
}

#[test]
fn device_formatting_is_metadata_only_and_never_reads_back() {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let device = builder
        .register_device_backend(
            DeviceIdentity::new("observation-device", "1.0.0", "metadata")
                .with_memory_domain(MemoryDomain::Device),
            MetadataDevice,
        )
        .unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let options = TensorOptions::default().with_device(device);
        let tensor = Tensor::zeros_with(&[1], options).unwrap();
        let pending = Tensor::empty_with(&[1], options).unwrap();
        let before = runtime.memory_stats();

        for text in [tensor.to_string(), pending.to_string()] {
            assert_eq!(
                text,
                "tensor(<device values: copy to the CPU to print>, dtype=f32, \
                 device=observation-device)"
            );
        }
        for text in [format!("{tensor:?}"), format!("{pending:?}")] {
            assert!(text.contains("shape=[1]"), "{text}");
            assert!(text.contains("device=observation-device"), "{text}");
        }

        assert_eq!(runtime.memory_stats(), before);
        assert_eq!(tensor.item::<f32>().unwrap_err().kind(), ErrorKind::Device);
    });
}
