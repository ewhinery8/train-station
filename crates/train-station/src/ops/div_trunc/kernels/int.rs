//! Integer `div_trunc`: the quotient rounded toward zero. A zero divisor and a signed
//! minimum divided by -1 (whose quotient does not fit) are rejected, never wrapped or trapped.

use crate::ops::div_trunc::DIV_TRUNC;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::div_trunc) struct DivTruncIntBody;

impl IntBody for DivTruncIntBody {
    const OP: IntOp = IntOp::DivTrunc;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const FALLIBLE: bool = true;
    const REJECTION: &'static str = "div_trunc: division by zero or signed minimum divided by -1";

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        self.apply_checked(left, right).0
    }

    /// The pair is rejected for a zero divisor and for `MIN / -1` of a signed type. A rejected
    /// pair divides by one instead, so the hardware divide never traps.
    #[inline(always)]
    fn apply_checked<T: IntElement>(self, left: T, right: T) -> (T, bool) {
        let overflow = T::SIGNED && left == T::MIN && right == !T::ZERO;
        let rejected = right == T::ZERO || overflow;
        let divisor = if rejected { T::ONE } else { right };
        (left.quotient(divisor), rejected)
    }
}

integer_portable_only!(
    DivTruncIntBody,
    DIV_TRUNC,
    "div_trunc",
    DivTruncIntCpuPortableKernel
);
