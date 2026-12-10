use crate::ops::shared::bodies::BoolBinaryBody;
use crate::ops::shared::lanes::ByteLanes;

use crate::ops::logical_and::LOGICAL_AND;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logical_and) struct LogicalAndBody;

impl BoolBinaryBody for LogicalAndBody {
    #[inline(always)]
    fn apply_bytes<B: ByteLanes>(self, left: B, right: B) -> B {
        left.bit_and(right)
    }
}

crate::elementwise_kernels!(
    bool_binary,
    LogicalAndBody,
    LOGICAL_AND,
    "logical_and",
    LogicalAndCpuScalarKernel,
    LogicalAndCpuSseKernel,
    LogicalAndCpuAvx2Kernel,
    LogicalAndCpuAvx512Kernel
);
