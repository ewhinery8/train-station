use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::lanes::WideLanes;

use crate::ops::atan2::ATAN2;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::atan2) struct Atan2Body;

impl BinaryBody for Atan2Body {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, y: L, x: L) -> L {
        crate::ops::shared::math::atan::atan2_lanes(y, x)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, y: L, x: L) -> L {
        crate::ops::atan2::math::atan2_f64(y, x)
    }
}

crate::elementwise_kernels!(
    binary_half,
    Atan2Body,
    ATAN2,
    "atan2",
    Atan2CpuScalarKernel,
    Atan2CpuSseKernel,
    Atan2CpuAvx2Kernel,
    Atan2CpuAvx512Kernel,
    "1.0.0"
);
