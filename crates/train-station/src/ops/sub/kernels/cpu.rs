// Both lane traits are imported: `apply` names `Lanes`, the shared formula is a `LaneOps` generic,
// and no function calls a lane method on a `Lanes`-bounded value.
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;

use crate::ops::sub::SUB;

/// `left - right`, one IEEE rounding.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct SubBody;

impl BinaryBody for SubBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        subtract(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        subtract(left, right)
    }
}

#[inline(always)]
fn subtract<L: LaneOps>(left: L, right: L) -> L {
    left.sub(right)
}

crate::elementwise_kernels!(
    binary_half,
    SubBody,
    SUB,
    "sub",
    SubCpuScalarKernel,
    SubCpuSseKernel,
    SubCpuAvx2Kernel,
    SubCpuAvx512Kernel
);
