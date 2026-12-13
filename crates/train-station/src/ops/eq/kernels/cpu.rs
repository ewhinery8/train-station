use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::eq::EQ;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::eq) struct EqBody;

impl CompareBody for EqBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmpeq(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmpeq(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    EqBody,
    EQ,
    "eq",
    EqCpuScalarKernel,
    EqCpuSseKernel,
    EqCpuAvx2Kernel,
    EqCpuAvx512Kernel
);
