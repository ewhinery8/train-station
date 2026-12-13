//! `maximum` VJP. Compare masks select the seed; a loser is exact zero.

use crate::error::TensorError;
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, RequestedVjp, SaveRequirements, SaveSet, SavedValue,
};
use crate::ops::maximum::Maximum;
use crate::ops::shared::bodies::TernaryBody;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::extrema::extremum_slot;
use crate::ops::shared::pair_vjp::{Dtyped, full_pair, requested_pair, save_both};
use crate::tensor::Tensor;

#[derive(Clone, Copy)]
struct LeftSlot;

impl TernaryBody for LeftSlot {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L {
        extremum_slot(seed, left, right, true, true)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, left: L, right: L) -> L {
        crate::ops::maximum::extremum_slot_f64::<L, true, true>(seed, left, right)
    }
}

#[derive(Clone, Copy)]
struct RightSlot;

impl TernaryBody for RightSlot {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L {
        extremum_slot(seed, left, right, true, false)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, left: L, right: L) -> L {
        crate::ops::maximum::extremum_slot_f64::<L, true, false>(seed, left, right)
    }
}

impl Differentiation for Maximum {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: save_both,
        vjp: maximum_requested,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        full_pair(
            saved,
            cotangents,
            "maximum cotangent is missing",
            Dtyped(LeftSlot),
            Dtyped(RightSlot),
        )
    }
}

fn maximum_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
    requested_pair(
        request,
        "maximum cotangent is missing",
        Dtyped(LeftSlot),
        Dtyped(RightSlot),
    )
}
