use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::act::{relu_grad, relu_lanes};
use crate::ops::shared::math::act_f64::{relu_f64, relu_vjp_f64};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::relu) struct ReluBody;

impl UnaryBody for ReluBody {
    const F64: bool = true;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        relu_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        relu_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::relu) struct ReluVjpBody;

impl BinaryBody for ReluVjpBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        relu_grad(seed, input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        relu_vjp_f64(seed, input)
    }
}
