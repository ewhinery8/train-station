use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::neg) struct NegBody;

impl UnaryBody for NegBody {
    const F64: bool = true;
    const COMPLEX: u8 = 8;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        input.neg()
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, input: L) -> L {
        input.neg()
    }
}
