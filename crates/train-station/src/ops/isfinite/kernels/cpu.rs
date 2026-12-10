use crate::ops::shared::bodies::ClassifyBody;
use crate::ops::shared::lanes::{LaneMask, Lanes};

use crate::ops::isfinite::ISFINITE;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::isfinite) struct IsFiniteBody;

impl ClassifyBody for IsFiniteBody {
    #[inline(always)]
    fn apply_mask<L: Lanes>(self, input: L) -> L::Mask {
        input
            .cmpeq(input)
            .and(input.abs().cmpne(L::splat(f32::INFINITY)))
    }

    #[inline(always)]
    fn integral_byte(self) -> u8 {
        1
    }
}

crate::elementwise_kernels!(
    classify,
    IsFiniteBody,
    ISFINITE,
    "isfinite",
    IsFiniteCpuScalarKernel,
    IsFiniteCpuSseKernel,
    IsFiniteCpuAvx2Kernel,
    IsFiniteCpuAvx512Kernel
);
