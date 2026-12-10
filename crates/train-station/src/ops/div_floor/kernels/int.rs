//! Exact integer floor division with a zero-divisor rejection and safe signed MIN/-1.

use crate::ops::div_floor::DIV_FLOOR;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::div_floor) struct DivFloorIntBody;

impl IntBody for DivFloorIntBody {
    const OP: IntOp = IntOp::DivFloor;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const FALLIBLE: bool = true;
    const REJECTION: &'static str = "div_floor: division by zero";

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        self.apply_checked(left, right).0
    }

    #[inline(always)]
    fn apply_checked<T: IntElement>(self, left: T, right: T) -> (T, bool) {
        let rejected = right == T::ZERO;
        let wrapped_minimum = T::SIGNED && left == T::MIN && right == !T::ZERO;
        // Neither rejected zero nor MIN/-1 may reach a hardware division. The latter's
        // approved result is MIN, so division by one supplies it without overflowing.
        let divisor = if rejected || wrapped_minimum {
            T::ONE
        } else {
            right
        };
        let quotient = left.quotient(divisor);
        let floor = if T::SIGNED
            && (left < T::ZERO) != (divisor < T::ZERO)
            && left.fmod(divisor) != T::ZERO
        {
            quotient.wrapping_sub(T::ONE)
        } else {
            quotient
        };
        (floor, rejected)
    }
}

integer_portable_only!(
    DivFloorIntBody,
    DIV_FLOOR,
    "div_floor",
    DivFloorIntCpuPortableKernel
);
