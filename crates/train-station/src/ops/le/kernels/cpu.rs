use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::le::LE;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::le) struct LeBody;

impl CompareBody for LeBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmple(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmple(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    LeBody,
    LE,
    "le",
    LeCpuScalarKernel,
    LeCpuSseKernel,
    LeCpuAvx2Kernel,
    LeCpuAvx512Kernel
);
