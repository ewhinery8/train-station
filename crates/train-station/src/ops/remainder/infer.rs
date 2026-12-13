//! Output inference of half, float or integer floor remainder.

use crate::error::TensorError;
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::{Operands, infer_half_float_or_integer_pair};

/// Two operands of one dtype: F16, Bf16, F32, F64 or one integer dtype (the output has the
/// operand dtype). A mixed pair never reaches inference: promotion has converted it.
pub(super) fn infer_pair(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_half_float_or_integer_pair(name, inputs, (Operands::Pair, OutputKind::Input))
}
