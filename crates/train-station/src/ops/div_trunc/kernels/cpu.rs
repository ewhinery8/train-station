//! Float `div_trunc`: `trunc(left / right)` in the operand dtype, one IEEE division and an exact
//! round toward zero (ATen's floating `div_trunc`). One body serves the F32 and F64 kernels; the
//! F32 kernels also serve F16 and Bf16 with ATen's two half truncation classes.

// Both lane traits are imported: `apply` names `Lanes`, the shared formulas are `LaneOps` generics,
// and no function calls a lane method on a `Lanes`-bounded value.
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lane_ops::{LaneOps, round_lanes};
use crate::ops::shared::lanes::Lanes;

use crate::ops::div_trunc::DIV_TRUNC;

/// `trunc(left / right)`. Infinities and NaN follow IEEE: a zero divisor gives `+-inf` (`0 / 0` is
/// NaN), `trunc(inf)` is `inf`, and a zero quotient keeps the sign of the true quotient.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::div_trunc) struct DivTruncBody;

impl BinaryBody for DivTruncBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        quotient(left, right)
    }

    /// The general class of a half quotient (a divisor that is not a single element): ATen rounds
    /// the F32 quotient to the half before truncating, `trunc(narrow(a / b))`.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        Lanes::trunc(round_lanes::<H, L>(Lanes::div(left, right)))
    }

    /// The single-element class: the quotient truncates in F32 and the store rounds it to the
    /// half, `narrow(trunc(a / b))`.
    #[inline(always)]
    fn apply_half_single<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        self.apply(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        quotient(left, right)
    }
}

#[inline(always)]
fn quotient<L: LaneOps>(left: L, right: L) -> L {
    left.div(right).trunc_toward_zero()
}

crate::elementwise_kernels!(
    binary_half_quotient,
    DivTruncBody,
    DIV_TRUNC,
    "div_trunc",
    DivTruncCpuScalarKernel,
    DivTruncCpuSseKernel,
    DivTruncCpuAvx2Kernel,
    DivTruncCpuAvx512Kernel
);
