use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::lanes::WideLanes;
use crate::ops::shared::math::logaddexp::logaddexp_lanes;

use crate::ops::logaddexp::LOGADDEXP;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::logaddexp) struct LogAddExpBody;

impl BinaryBody for LogAddExpBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        logaddexp_lanes(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        crate::ops::shared::math::logaddexp::logaddexp_f64(left, right)
    }
}

crate::elementwise_kernels!(
    binary_half,
    LogAddExpBody,
    LOGADDEXP,
    "logaddexp",
    LogAddExpCpuScalarKernel,
    LogAddExpCpuSseKernel,
    LogAddExpCpuAvx2Kernel,
    LogAddExpCpuAvx512Kernel,
    "1.0.0"
);
