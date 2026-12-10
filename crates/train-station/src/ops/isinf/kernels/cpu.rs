use crate::ops::shared::bodies::ClassifyBody;
use crate::ops::shared::lanes::Lanes;

use crate::ops::isinf::ISINF;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::isinf) struct IsInfBody;

impl ClassifyBody for IsInfBody {
    #[inline(always)]
    fn apply_mask<L: Lanes>(self, input: L) -> L::Mask {
        input.abs().cmpeq(L::splat(f32::INFINITY))
    }

    #[inline(always)]
    fn integral_byte(self) -> u8 {
        0
    }
}

crate::elementwise_kernels!(
    classify,
    IsInfBody,
    ISINF,
    "isinf",
    IsInfCpuScalarKernel,
    IsInfCpuSseKernel,
    IsInfCpuAvx2Kernel,
    IsInfCpuAvx512Kernel
);
