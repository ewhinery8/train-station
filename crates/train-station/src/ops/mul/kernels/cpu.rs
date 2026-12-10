// Both lane traits are imported: `apply` names `Lanes`, the shared formula is a `LaneOps` generic,
// and no function calls a lane method on a `Lanes`-bounded value.
use crate::ops::shared::bodies::{BinaryBody, RepairedBinaryBody};
use crate::ops::shared::lane_ops::{LaneOps, canonical_nan};
use crate::ops::shared::lanes::Lanes;

use crate::ops::mul::MUL;

/// `left * right`, one IEEE rounding; the first NaN input in logical order wins.
///
/// A NaN result is the first NaN of `(left, right)` with its sign and payload and the quiet bit
/// set, or the default NaN (`0xffc00000`, F64 `0xfff8000000000000`) when neither input is NaN
/// (zero times infinity). The hardware picks the payload by operand slot, which the compiler may
/// swap for a commutative multiply, so the rule is applied explicitly. Finite, infinite and
/// signed-zero products are the unrepaired IEEE product.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct MulBody;

impl BinaryBody for MulBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        multiply(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        multiply(left, right)
    }
}

impl RepairedBinaryBody for MulBody {
    #[inline(always)]
    fn raw<L: LaneOps>(left: L, right: L) -> L {
        left.mul(right)
    }
}

/// The formula for both element types: one multiply, then the NaN repair when any lane is NaN.
#[inline(always)]
fn multiply<L: LaneOps>(left: L, right: L) -> L {
    canonical_nan((left, right), MulBody::raw(left, right))
}

crate::elementwise_kernels!(
    binary_half_packed_nan,
    MulBody,
    MUL,
    "mul",
    MulCpuScalarKernel,
    MulCpuSseKernel,
    MulCpuAvx2Kernel,
    MulCpuAvx512Kernel,
    "1.0.0"
);
