use crate::ops::shared::bodies::BoolBinaryBody;
use crate::ops::shared::lanes::ByteLanes;

use crate::ops::logical_or::LOGICAL_OR;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logical_or) struct LogicalOrBody;

impl BoolBinaryBody for LogicalOrBody {
    #[inline(always)]
    fn apply_bytes<B: ByteLanes>(self, left: B, right: B) -> B {
        left.bit_or(right)
    }
}

crate::elementwise_kernels!(
    bool_binary,
    LogicalOrBody,
    LOGICAL_OR,
    "logical_or",
    LogicalOrCpuScalarKernel,
    LogicalOrCpuSseKernel,
    LogicalOrCpuAvx2Kernel,
    LogicalOrCpuAvx512Kernel
);
