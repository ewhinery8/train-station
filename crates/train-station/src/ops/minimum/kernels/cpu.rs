use crate::ops::minimum::MINIMUM;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::extrema::minimum_lanes;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::minimum) struct MinimumBody;

impl BinaryBody for MinimumBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        minimum_lanes(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        crate::ops::maximum::extremum_f64::<L, false>(left, right)
    }
}

crate::elementwise_kernels!(
    binary_half,
    MinimumBody,
    MINIMUM,
    "minimum",
    MinimumCpuScalarKernel,
    MinimumCpuSseKernel,
    MinimumCpuAvx2Kernel,
    MinimumCpuAvx512Kernel,
    "1.0.0"
);
