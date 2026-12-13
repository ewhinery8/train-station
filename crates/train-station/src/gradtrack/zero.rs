//! Typed zero cotangents from metadata, without retaining or realizing primal backing.

use crate::dtype::CatalogDtypeId;
use crate::error::TensorError;
use crate::execution::{ReadyValue, Value};
use crate::layout::Layout;
use crate::runtime::{DeviceInstance, Runtime};
use crate::tensor::Tensor;

pub(crate) fn zeros_like_shape(source: &Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    zeros_for(
        source.value().runtime(),
        shape,
        (source.value().dtype(), *source.device()),
    )
}

pub(super) fn zeros_for(
    runtime: &Runtime,
    shape: &[usize],
    (dtype, device): (CatalogDtypeId, DeviceInstance),
) -> Result<Tensor, TensorError> {
    let descriptor = runtime.dtype(dtype).expect("recorded cotangent dtype");
    let layout = Layout::from_shape(shape, descriptor.element_stride())?;
    let lease = crate::tensor::initialize_empty_fallback(runtime, (&layout, dtype, device))?;

    Ok(Tensor::from_value(Value::ready(ReadyValue {
        runtime: runtime.clone(),
        dtype,
        layout,
        device,
        lease,
    })))
}
