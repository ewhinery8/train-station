use crate::ops::shared::bodies::BoolUnaryBody;
use crate::ops::shared::lanes::ByteLanes;

use crate::ops::logical_not::LOGICAL_NOT;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logical_not) struct LogicalNotBody;

impl BoolUnaryBody for LogicalNotBody {
    #[inline(always)]
    fn apply_bytes<B: ByteLanes>(self, input: B) -> B {
        input.bit_xor(B::splat(1))
    }
}

crate::elementwise_kernels!(
    bool_unary,
    LogicalNotBody,
    LOGICAL_NOT,
    "logical_not",
    LogicalNotCpuScalarKernel,
    LogicalNotCpuSseKernel,
    LogicalNotCpuAvx2Kernel,
    LogicalNotCpuAvx512Kernel
);
