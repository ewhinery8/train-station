//! Truth-reduction inference and storage-format selection shared with `any`.

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, DtypeIdentity, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, U8_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::KernelSignature;
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::reduction;
use crate::ops::shared::reduction::family::{reduced_output, require_cpu, single_input};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::CPU_DEVICE;

/// Native word width and magnitude mask: signed zero is false, including complex components.
pub(super) fn truth_format(dtype: DtypeIdentity) -> Option<(usize, u128)> {
    if let Some(lane) = IntLane::of(dtype) {
        return Some((lane.bytes(), u128::MAX));
    }
    Some(
        if dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity() {
            (2, 0x7fff)
        } else if dtype == F32_DTYPE.identity() {
            (4, 0x7fff_ffff)
        } else if dtype == F64_DTYPE.identity() {
            (8, 0x7fff_ffff_ffff_ffff)
        } else if dtype == C64_DTYPE.identity() {
            (8, 0x7fff_ffff_7fff_ffff)
        } else if dtype == C128_DTYPE.identity() {
            (16, 0x7fff_ffff_ffff_ffff_7fff_ffff_ffff_ffff)
        } else {
            return None;
        },
    )
}

fn output_dtype(input: DtypeIdentity) -> &'static Dtype {
    if input == U8_DTYPE.identity() {
        &U8_DTYPE
    } else {
        &BOOL_DTYPE
    }
}

pub(crate) fn infer_mask(
    name: &str,
    attributes: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;
    if attributes.dims().len() <= 1
        && (input.dtype == F32_DTYPE.identity() || input.dtype == BOOL_DTYPE.identity())
    {
        return reduction::mask::infer_mask(name, attributes, inputs);
    }
    if truth_format(input.dtype).is_none() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires a float, complex, bool, or integer dtype"),
        ));
    }
    require_cpu(input, name)?;

    let plan = Reduction::prepare(input.shape(), attributes)?;
    reduced_output(&plan, output_dtype(input.dtype))
}

pub(crate) fn matches_mask(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    if input.dtype == F32_DTYPE.identity() || input.dtype == BOOL_DTYPE.identity() {
        return reduction::mask::matches_mask(options, signature);
    }
    let Some((width, _)) = truth_format(input.dtype) else {
        return false;
    };
    if input.device != CPU_DEVICE
        || input.layout.element_stride() != width
        || output.device != CPU_DEVICE
        || output.dtype != output_dtype(input.dtype).identity()
    {
        return false;
    }

    let Ok(plan) = Reduction::prepare(input.shape(), options) else {
        return false;
    };

    output.shape() == plan.output_shape()
        && output.layout.is_contiguous()
        && output.layout.element_stride() == 1
}
