use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::Lanes;

use crate::ops::ge::GE;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::ge) struct GeBody;

impl CompareBody for GeBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask {
        left.cmpge(right)
    }

    #[inline(always)]
    fn apply_mask_f64<L: CompareLanes>(self, left: L, right: L) -> L::Mask {
        left.cmpge(right)
    }
}

crate::elementwise_kernels!(
    compare_half,
    GeBody,
    GE,
    "ge",
    GeCpuScalarKernel,
    GeCpuSseKernel,
    GeCpuAvx2Kernel,
    GeCpuAvx512Kernel
);
