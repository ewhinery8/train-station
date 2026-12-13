//! Integer floor `remainder`: the sign of the divisor (`torch.remainder`, Python `%`).
//! A zero divisor is rejected; `MIN % -1` is 0 and never traps.

use crate::ops::remainder::REMAINDER;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::remainder) struct RemainderIntBody;

impl IntBody for RemainderIntBody {
    const OP: IntOp = IntOp::FloorRem;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const FALLIBLE: bool = true;
    const REJECTION: &'static str = "remainder: division by zero";

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        self.apply_checked(left, right).0
    }

    /// The truncating remainder, plus the divisor when it is nonzero and its sign differs from
    /// the divisor's (ATen's `remainder_kernel` for integers). A zero divisor rejects the pair;
    /// a divisor of one replaces the rejected zero and a signed -1 (whose remainder is 0 for
    /// every dividend, `MIN` included), so the hardware divide never traps. An unsigned pair
    /// never differs from the truncating remainder. The correction cannot overflow: the modulus
    /// and the divisor have opposite signs.
    #[inline(always)]
    fn apply_checked<T: IntElement>(self, left: T, right: T) -> (T, bool) {
        let rejected = right == T::ZERO;
        let divisor = if rejected || (T::SIGNED && right == !T::ZERO) {
            T::ONE
        } else {
            right
        };
        let modulus = left.fmod(divisor);
        let corrected =
            T::SIGNED && modulus != T::ZERO && ((modulus < T::ZERO) != (divisor < T::ZERO));
        let floor = if corrected {
            modulus.wrapping_add(divisor)
        } else {
            modulus
        };
        (floor, rejected)
    }
}

integer_portable_only!(
    RemainderIntBody,
    REMAINDER,
    "remainder",
    RemainderIntCpuPortableKernel
);
