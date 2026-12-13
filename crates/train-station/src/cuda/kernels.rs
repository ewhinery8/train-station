//! Typed public kernel registration; eligibility never moves work to the CPU.
use std::sync::Arc;

use crate::cuda::context::{Context, KernelEntry};
use crate::cuda::kernel_signature::{supports_binary, supports_matmul};
use crate::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::OperationIdentity;
use crate::ops::Matmul;
use crate::runtime::ProviderIdentity;
use crate::{DeviceInstance, RuntimeBuilder, TensorError};

/// The two equal-shape elementwise F32 operations the provider implements.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum BinaryOp {
    Add,
    Mul,
}

struct BinaryKernel {
    context: Arc<Context>,
    op: BinaryOp,
    vector: bool,
}

struct MatmulKernel(Arc<Context>);

/// Kernel name of the four-lane vector Add and Mul. It runs only where the call is at least four
/// elements long and every operand starts 16-byte aligned; the scalar kernel, named by the
/// context's family label, takes every other call. Both ship at the base version.
pub(crate) const VECTOR_KERNEL: &str = "cuda-vector";

// SAFETY: equal-shape dense F32 inputs, offsets and exact tail bounds are
// checked before binding. Native code preserves ordered NaN and F32 rounding for
// both Add and Mul; broadcast, strided and non-F32 signatures are declined.
unsafe impl Kernel for BinaryKernel {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        supports_binary(self.context.identity, signature, self.vector)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let mut count = call.outputs()[0].spec().layout.numel() as u64;
        if count == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let mut left = call.inputs()[0]
            .as_ptr()
            .wrapping_add(call.inputs()[0].spec().layout.byte_offset())
            as u64;
        let mut right = call.inputs()[1]
            .as_ptr()
            .wrapping_add(call.inputs()[1].spec().layout.byte_offset())
            as u64;
        let mut output = call.outputs()[0].as_mut_ptr() as u64;

        let flight = self
            .context
            .launch(call.device().expect("bound CUDA device"))?;

        let (kernel, elements) = match (self.op, self.vector) {
            (BinaryOp::Add, true) => (KernelEntry::AddVector, 1024),
            (BinaryOp::Add, false) => (KernelEntry::Add, 256),
            (BinaryOp::Mul, true) => (KernelEntry::MulVector, 1024),
            (BinaryOp::Mul, false) => (KernelEntry::Mul, 256),
        };

        // Test builds may repeat the (idempotent) launch to make the unfused source slow.
        #[cfg(test)]
        let launches = 1 + crate::cuda::fused::SOURCE_EXTRA.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let launches = 1;

        for _ in 0..launches {
            flight.kernel(
                (kernel, [count.div_ceil(elements) as u32, 1], [256, 1]),
                &mut [
                    (&mut left as *mut u64).cast(),
                    (&mut right as *mut u64).cast(),
                    (&mut output as *mut u64).cast(),
                    (&mut count as *mut u64).cast(),
                ],
            )?;
        }

        flight.submit()
    }
}

// SAFETY: admission checks rank-2 F32 shapes, matching K and base-address output.
// Core layouts prove input spans, including signed strides and offsets. The kernel
// guards M/N/K tails and uses only the ascending-K FMA chain, including VJPs.
unsafe impl Kernel for MatmulKernel {
    type Attributes = Matmul;
    const CPU_ONLY: bool = false;
    fn supports(&self, _: &Matmul, signature: KernelSignature<'_>) -> bool {
        supports_matmul(self.0.identity, signature)
    }

    fn run(&self, _: &Matmul, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if call.outputs()[0].spec().layout.numel() == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let left_spec = call.inputs()[0].spec();
        let right_spec = call.inputs()[1].spec();

        let mut rows = left_spec.shape()[0] as u64;
        let mut inner = left_spec.shape()[1] as u64;
        let mut columns = right_spec.shape()[1] as u64;

        let mut left_row = (left_spec.layout.byte_strides()[0] / 4) as i64;
        let mut left_inner = (left_spec.layout.byte_strides()[1] / 4) as i64;
        let mut right_inner = (right_spec.layout.byte_strides()[0] / 4) as i64;
        let mut right_column = (right_spec.layout.byte_strides()[1] / 4) as i64;

        let mut left = call.inputs()[0]
            .as_ptr()
            .wrapping_add(left_spec.layout.byte_offset()) as u64;
        let mut right = call.inputs()[1]
            .as_ptr()
            .wrapping_add(right_spec.layout.byte_offset()) as u64;
        let mut output = call.outputs()[0].as_mut_ptr() as u64;

        let flight = self.0.launch(call.device().expect("bound CUDA device"))?;
        flight.kernel(
            (
                KernelEntry::Matmul,
                [columns.div_ceil(32) as u32, rows.div_ceil(32) as u32],
                [16, 16],
            ),
            &mut [
                (&mut left as *mut u64).cast(),
                (&mut right as *mut u64).cast(),
                (&mut output as *mut u64).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut columns as *mut u64).cast(),
                (&mut inner as *mut u64).cast(),
                (&mut left_row as *mut i64).cast(),
                (&mut left_inner as *mut i64).cast(),
                (&mut right_inner as *mut i64).cast(),
                (&mut right_column as *mut i64).cast(),
            ],
        )?;
        flight.submit()
    }
}

/// Proves every fallible registration before the caller inserts the backend.
pub(crate) fn registrations(
    builder: &RuntimeBuilder,
    context: &Context,
    device: DeviceInstance,
) -> Result<[KernelSpec; 5], TensorError> {
    // Context domains are disjoint; catalog indices distinguish their priorities.
    let priority = device
        .index()
        .checked_mul(2)
        .and_then(|index| index.checked_add(1))
        .and_then(|index| i32::try_from(index).ok())
        .filter(|index| *index < i32::MAX)
        .ok_or_else(|| crate::cuda::error("CUDA context count exceeds kernel priority extent"))?;

    let provider = ProviderIdentity::of::<super::CudaProvider>("1.0.0")
        .with_instance(context.identity.context_instance())
        .with_portable_name("train-station::cuda");
    let spec = |operation, name, priority| KernelSpec {
        operation: OperationIdentity {
            name: operation,
            version: "1.0.0",
        },
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority,
        provider,
    };

    let scalar = context.identity.context;
    let specs = [
        spec("add", scalar, priority),
        spec("add", VECTOR_KERNEL, priority + 1),
        spec("mul", scalar, priority),
        spec("mul", VECTOR_KERNEL, priority + 1),
        spec("matmul", scalar, priority),
    ];

    for spec in &specs[..4] {
        builder.validate_kernel_registration::<BinaryKernel>(*spec)?;
    }
    builder.validate_kernel_registration::<MatmulKernel>(specs[4])?;

    Ok(specs)
}

pub(crate) fn install(
    builder: &mut RuntimeBuilder,
    context: &Arc<Context>,
    specs: [KernelSpec; 5],
) -> Result<(), TensorError> {
    for (index, spec) in specs[..4].iter().enumerate() {
        builder.register_kernel(
            *spec,
            BinaryKernel {
                context: Arc::clone(context),
                op: if index < 2 {
                    BinaryOp::Add
                } else {
                    BinaryOp::Mul
                },
                vector: index % 2 == 1,
            },
        )?;
    }
    builder.register_kernel(specs[4], MatmulKernel(Arc::clone(context)))
}
