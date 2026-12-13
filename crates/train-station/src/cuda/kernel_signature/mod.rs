//! Host-only admission for the authored CUDA pointer loops.

use std::any::TypeId;

use crate::kernel::KernelSignature;
use crate::operation::OperationIdentity;
use crate::ops::{Add, Matmul, Mul};
use crate::runtime::DeviceIdentity;
use crate::{ErrorKind, F32_DTYPE, RuntimeBuilder, TensorError};

/// Requires each authored kernel's public name to denote its exact Rust operation.
///
/// Kernel registration alone checks only the name, version and attribute type, so
/// another operation sharing `add`, `mul` or `matmul` must be refused before any
/// kernel is registered for it.
pub(crate) fn require_supported_operations(builder: &RuntimeBuilder) -> Result<(), TensorError> {
    for (name, operation) in [
        ("add", TypeId::of::<Add>()),
        ("mul", TypeId::of::<Mul>()),
        ("matmul", TypeId::of::<Matmul>()),
    ] {
        let identity = OperationIdentity {
            name,
            version: "1.0.0",
        };
        let supported = builder
            .lookup_operation(identity)
            .is_some_and(|descriptor| descriptor.operation_type() == operation);

        if !supported {
            return Err(TensorError::new(
                ErrorKind::Device,
                format!("CUDA kernels require the canonical {name}@1.0.0 operation"),
            ));
        }
    }

    Ok(())
}

fn supports_f32_pair(device: DeviceIdentity, signature: KernelSignature<'_>) -> bool {
    signature.inputs.len() == 2
        && signature.outputs.len() == 1
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                spec.device == device
                    && spec.dtype == F32_DTYPE.identity()
                    && spec.layout.element_stride() == 4
                    && spec.layout.byte_offset().is_multiple_of(4)
            })
        // The native kernels write from the allocation base, not the output offset.
        && signature.outputs[0].layout.byte_offset() == 0
        && signature.outputs[0].layout.is_contiguous()
}

pub(crate) fn supports_binary(
    device: DeviceIdentity,
    signature: KernelSignature<'_>,
    vector: bool,
) -> bool {
    supports_f32_pair(device, signature)
        && signature.inputs[0].shape() == signature.inputs[1].shape()
        && signature.inputs[0].shape() == signature.outputs[0].shape()
        && signature
            .inputs
            .iter()
            .all(|spec| spec.layout.is_contiguous())
        && (!vector
            || (signature.outputs[0].layout.numel() >= 4
                && signature
                    .inputs
                    .iter()
                    .all(|spec| spec.layout.byte_offset().is_multiple_of(16))))
        && signature.outputs[0].layout.numel().div_ceil(256) <= i32::MAX as usize
}

pub(crate) fn supports_matmul(device: DeviceIdentity, signature: KernelSignature<'_>) -> bool {
    if !supports_f32_pair(device, signature)
        || signature.inputs.iter().any(|spec| {
            spec.rank() != 2
                || spec
                    .layout
                    .byte_strides()
                    .iter()
                    .any(|stride| stride % 4 != 0)
        })
        || signature.outputs[0].rank() != 2
    {
        return false;
    }

    let left = signature.inputs[0].shape();
    let right = signature.inputs[1].shape();
    let output = signature.outputs[0].shape();

    left[1] == right[0]
        && output == [left[0], right[1]]
        // Empty outputs return Ready before constructing a native flight. K=0
        // with nonempty output still launches to initialize every output to +0.
        && (signature.outputs[0].layout.numel() == 0
            || (output[0].div_ceil(32) <= 65535
                && output[1].div_ceil(32) <= i32::MAX as usize))
}

#[cfg(test)]
mod tests;
