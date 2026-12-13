use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::ne::NE;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::ne) struct NeBody;

impl CompareBody for NeBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmpne(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmpne(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    NeBody,
    NE,
    "ne",
    NeCpuScalarKernel,
    NeCpuSseKernel,
    NeCpuAvx2Kernel,
    NeCpuAvx512Kernel
);
