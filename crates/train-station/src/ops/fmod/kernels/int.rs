//! Integer `fmod`: the truncating remainder, the sign of the dividend (C `%`, `torch.fmod`).
//! A zero divisor is rejected; `MIN % -1` is 0 and never traps.

use crate::ops::fmod::FMOD;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_portable_only;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::fmod) struct FmodIntBody;

impl IntBody for FmodIntBody {
    const OP: IntOp = IntOp::Rem;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const FALLIBLE: bool = true;
    const REJECTION: &'static str = "fmod: division by zero";

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        self.apply_checked(left, right).0
    }

    /// A zero divisor rejects the pair. A divisor of one replaces the rejected zero and a
    /// signed -1 (whose fmod is 0 for every dividend, `MIN` included), so the hardware
    /// divide never traps.
    #[inline(always)]
    fn apply_checked<T: IntElement>(self, left: T, right: T) -> (T, bool) {
        let rejected = right == T::ZERO;
        let divisor = if rejected || (T::SIGNED && right == !T::ZERO) {
            T::ONE
        } else {
            right
        };

        (left.fmod(divisor), rejected)
    }
}

integer_portable_only!(FmodIntBody, FMOD, "fmod", FmodIntCpuPortableKernel);
