use crate::ops::maximum::MAXIMUM;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::extrema::maximum_lanes;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::maximum) struct MaximumBody;

impl BinaryBody for MaximumBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        maximum_lanes(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        crate::ops::maximum::extremum_f64::<L, true>(left, right)
    }
}

crate::elementwise_kernels!(
    binary_half,
    MaximumBody,
    MAXIMUM,
    "maximum",
    MaximumCpuScalarKernel,
    MaximumCpuSseKernel,
    MaximumCpuAvx2Kernel,
    MaximumCpuAvx512Kernel,
    "1.0.0"
);
