use crate::ops::shared::bodies::ClassifyBody;
use crate::ops::shared::lanes::Lanes;

use crate::ops::isnan::ISNAN;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::isnan) struct IsNanBody;

impl ClassifyBody for IsNanBody {
    #[inline(always)]
    fn apply_mask<L: Lanes>(self, input: L) -> L::Mask {
        input.cmpne(input)
    }

    #[inline(always)]
    fn integral_byte(self) -> u8 {
        0
    }
}

crate::elementwise_kernels!(
    classify,
    IsNanBody,
    ISNAN,
    "isnan",
    IsNanCpuScalarKernel,
    IsNanCpuSseKernel,
    IsNanCpuAvx2Kernel,
    IsNanCpuAvx512Kernel
);
