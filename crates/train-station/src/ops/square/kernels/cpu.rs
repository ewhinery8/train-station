// Both lane traits are imported: `apply` names `Lanes`, the shared formulas are `LaneOps` generics,
// and no function calls a lane method on a `Lanes`-bounded value.
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::Lanes;

use crate::ops::square::SQUARE;

/// `x * x`, one IEEE rounding.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::square) struct SquareBody;

impl UnaryBody for SquareBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        square(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, input: L) -> L {
        square(input)
    }
}

#[inline(always)]
fn square<L: LaneOps>(input: L) -> L {
    input.mul(input)
}

/// `gy * (2x)`: the seed times the doubled input, each product rounded once.
#[derive(Clone, Copy)]
pub(in crate::ops::square) struct SquareVjpBody;

impl BinaryBody for SquareVjpBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, input: L) -> L {
        slope(gy, input)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: crate::ops::shared::lanes::Lanes>(
        self,
        seed: L,
        input: L,
    ) -> L {
        let slope = crate::ops::shared::lane_ops::round_lanes::<H, L>(input.mul(L::splat(2.0)));
        seed.mul(slope)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, gy: L, input: L) -> L {
        slope(gy, input)
    }
}

#[inline(always)]
fn slope<L: LaneOps>(gy: L, input: L) -> L {
    gy.mul(input.mul(L::splat(<L::Elem as LaneElement>::TWO)))
}

crate::elementwise_kernels!(
    unary_half,
    SquareBody,
    SQUARE,
    "square",
    SquareCpuScalarKernel,
    SquareCpuSseKernel,
    SquareCpuAvx2Kernel,
    SquareCpuAvx512Kernel
);
