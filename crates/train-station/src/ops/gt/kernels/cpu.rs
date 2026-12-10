use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::gt::GT;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::gt) struct GtBody;

impl CompareBody for GtBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmpgt(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmpgt(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    GtBody,
    GT,
    "gt",
    GtCpuScalarKernel,
    GtCpuSseKernel,
    GtCpuAvx2Kernel,
    GtCpuAvx512Kernel
);
