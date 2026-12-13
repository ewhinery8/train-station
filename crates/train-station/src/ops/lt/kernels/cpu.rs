use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::lt::LT;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::lt) struct LtBody;

impl CompareBody for LtBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmplt(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmplt(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    LtBody,
    LT,
    "lt",
    LtCpuScalarKernel,
    LtCpuSseKernel,
    LtCpuAvx2Kernel,
    LtCpuAvx512Kernel
);
