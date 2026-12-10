//! Integer `sign`: the body on the element type, portable and force-only SIMD kernels.

use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::vector::integer_candidates;
use crate::ops::sign::SIGN;

/// `(0 < x) - (x < 0)`: -1, 0 or 1 (an unsigned value gives 0 or 1, a Bool stays 0 or 1).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::sign) struct SignIntBody;

impl IntBody for SignIntBody {
    const OP: IntOp = IntOp::Sign;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;
    const UNARY: bool = true;

    #[inline(always)]
    fn apply<T: IntElement>(self, value: T, _unused: T) -> T {
        let positive = if value > T::ZERO { T::ONE } else { T::ZERO };
        let negative = if value < T::ZERO { T::ONE } else { T::ZERO };
        positive.wrapping_sub(negative)
    }
}

integer_candidates!(
    SignIntBody,
    SIGN,
    "sign",
    SignIntCpuPortableKernel,
    SignIntCpuSseKernel,
    SignIntCpuAvx2Kernel
);
