//! Mul is device-enabled in core: a registered device kernel receives equal-shape work and
//! its VJPs; everything it declines keeps the call-naming diagnostic; CPU Mul is unchanged.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::OperationIdentity;
use train_station::runtime::{CpuExecutionOptions, CpuThreading, ProviderIdentity};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError,
};

use super::support::{FOREIGN, Fake, State};

/// Host-backed fake Mul: contiguous F32 on the foreign context only, equal shapes plus the
/// one `[2, 3] * [1, 3]` row broadcast that lets the test reach a broadcast VJP.
struct FakeMul(Arc<AtomicUsize>);
// SAFETY: the fake context's allocations are host memory; inputs are read and the fresh
// output is written within their checked element counts before returning `Ready`.
unsafe impl Kernel for FakeMul {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 2
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.device == FOREIGN
                        && spec.dtype == F32_DTYPE.identity()
                        && spec.layout.is_contiguous()
                })
            && (signature.inputs[0].shape() == signature.inputs[1].shape()
                || (signature.inputs[0].shape() == [2, 3] && signature.inputs[1].shape() == [1, 3]))
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let count = call.outputs()[0].spec().layout.numel();
        let left = call.inputs()[0]
            .as_ptr()
            .wrapping_add(call.inputs()[0].spec().layout.byte_offset())
            .cast::<f32>();
        let right = call.inputs()[1]
            .as_ptr()
            .wrapping_add(call.inputs()[1].spec().layout.byte_offset())
            .cast::<f32>();
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();
        let columns = call.inputs()[1].spec().layout.numel();

        for index in 0..count {
            let right_index = if columns == count {
                index
            } else {
                index % columns
            };
            // SAFETY: `count` elements of both host-backed inputs and the fresh output; the
            // broadcast right operand has `columns` elements repeated per row.
            unsafe {
                output.add(index).write_unaligned(
                    left.add(index).read_unaligned() * right.add(right_index).read_unaligned(),
                )
            };
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime() -> (Runtime, train_station::DeviceInstance, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::new(State::default())))
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: OperationIdentity {
                    name: "mul",
                    version: "1.0.0",
                },
                identity: KernelIdentity {
                    name: "fake-device-mul",
                    version: "1.0.0",
                },
                priority: 1_000_000,
                provider: ProviderIdentity::of::<FakeMul>("1.0.0"),
            },
            FakeMul(Arc::clone(&calls)),
        )
        .unwrap();

    (builder.build().unwrap(), device, calls)
}

fn host(tensor: &Tensor, runtime: &Runtime) -> Vec<u32> {
    tensor
        .to_device(runtime.cpu_device().unwrap())
        .unwrap()
        .host_read::<f32>()
        .unwrap()
        .as_ref()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

#[test]
fn device_mul_routes_equal_shapes_and_vjps_to_the_device_kernel() {
    let (runtime, device, calls) = runtime();
    runtime.enter(|| {
        let left_values = [1.5f32, -0.0, 3.0, -2.0, 0.25];
        let right_values = [4.0f32, 5.0, -0.5, -8.0, 16.0];
        let on = |values: [f32; 5]| {
            Tensor::from_iter(values, &[5])
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap()
        };
        let (left, right) = (on(left_values), on(right_values));
        let output = left.mul(&right).unwrap();
        assert_eq!(output.device().identity(), FOREIGN);

        let expected: Vec<u32> = left_values
            .iter()
            .zip(right_values)
            .map(|(first, second)| (first * second).to_bits())
            .collect();
        assert_eq!(host(&output, &runtime), expected);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "forward uses the device kernel"
        );

        let seed_values = [0.5f32, -1.0, 2.0, -0.0, 4.0];
        let seed = Tensor::from_iter(seed_values, &[5])
            .unwrap()
            .to_device(&device)
            .unwrap();

        output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        let bits = |first: [f32; 5], second: [f32; 5]| -> Vec<u32> {
            first
                .iter()
                .zip(second)
                .map(|(first, second)| (first * second).to_bits())
                .collect()
        };

        assert_eq!(
            host(&left.grad().unwrap(), &runtime),
            bits(seed_values, right_values)
        );
        assert_eq!(
            host(&right.grad().unwrap(), &runtime),
            bits(seed_values, left_values)
        );

        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "both equal-shape VJPs use the device kernel, never the host body path"
        );
    });
}

#[test]
fn device_mul_declined_domains_keep_the_call_naming_diagnostic_without_host_access() {
    let (runtime, device, calls) = runtime();
    runtime.enter(|| {
        let matrix = Tensor::ones(&[2, 3]).unwrap().to_device(&device).unwrap();
        let strided = matrix.transpose(0, 1).unwrap();

        let error = strided
            .mul(&strided)
            .and_then(|output| output.eval().map(|_| ()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().contains("operation mul@1.0.0"), "{error}");
        assert!(
            error
                .message()
                .contains("requested devices: [controlled-device, controlled-device]"),
            "{error}"
        );

        // A broadcast the kernel does not implement is declined the same way.
        let other = Tensor::ones(&[2, 1]).unwrap().to_device(&device).unwrap();
        let error = matrix
            .mul(&other)
            .and_then(|output| output.eval().map(|_| ()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().contains("operation mul@1.0.0"), "{error}");

        // Mixed contexts are rejected at inference.
        let host_tensor = Tensor::ones(&[2, 3]).unwrap();
        assert_eq!(
            matrix.mul(&host_tensor).err().unwrap().kind(),
            ErrorKind::Device
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn device_broadcast_mul_vjp_is_rejected_before_any_host_access() {
    let (runtime, device, calls) = runtime();
    runtime.enter(|| {
        let wide = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let row = Tensor::from_iter([2.0f32, 3.0, 4.0], &[1, 3])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = wide.mul(&row).unwrap();

        assert_eq!(
            output
                .to_device(runtime.cpu_device().unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [2.0, 6.0, 12.0, 8.0, 15.0, 24.0]
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let seed = Tensor::ones(&[2, 3]).unwrap().to_device(&device).unwrap();
        let error = output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(
            error.message().contains("broadcast gradient reduction"),
            "{error}"
        );
        assert!(row.grad().is_none());
    });
}

#[test]
fn cpu_mul_selection_forward_and_small_vjp_are_unchanged() {
    let (runtime, _device, calls) = runtime();
    runtime.enter(|| {
        for count in [3usize, 1023, 1024, 2049] {
            let lhs: Vec<f32> = (0..count).map(|index| index as f32 * 0.5 - 3.0).collect();
            let rhs: Vec<f32> = (0..count).map(|index| 7.0 - index as f32 * 0.25).collect();

            let left = Tensor::from_iter(lhs.iter().copied(), &[count])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_iter(rhs.iter().copied(), &[count]).unwrap();

            let output = left.mul(&right).unwrap();
            let expected: Vec<f32> = lhs
                .iter()
                .zip(&rhs)
                .map(|(first, second)| first * second)
                .collect();

            assert_eq!(output.to_vec::<f32>().unwrap(), expected);
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::from_iter(vec![1.0f32; count], &[count]).unwrap())
                        .with_retain(false),
                )
                .unwrap();

            assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), rhs);
        }

        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "CPU Mul never reaches the device kernel"
        );
    });
}
