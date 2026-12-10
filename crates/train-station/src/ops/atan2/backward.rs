//! `atan2` VJP. Requested partials share one pass over the saved inputs.
//!
//! F32 calls the existing seeded partials, so each slope keeps its own square sum.
//! F64 shares one masked reciprocal. A single requested slot does not evaluate the other.

use crate::dtype::Half;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveRequirements,
    SaveSet, SavedOrigin, SavedValue,
};
use crate::ops::shared::adjoint::pointwise::{
    FusedPair, PairDemand, PairGradients, fused_pair_dtyped,
};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::pair_vjp::save_both;
use crate::ops::shared::sum::adjoint::sum_to;
use crate::tensor::Tensor;

use super::Atan2;

const MISSING: &str = "atan2 cotangent is missing";

#[derive(Clone, Copy)]
struct Atan2Slots;

impl FusedPair for Atan2Slots {
    #[inline(always)]
    fn pair_f32<L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        y: L,
        x: L,
    ) -> (L, L) {
        let dy = if LEFT {
            crate::ops::shared::math::atan::atan2_seeded_dy(seed, y, x)
        } else {
            L::splat(0.0)
        };
        let dx = if RIGHT {
            crate::ops::shared::math::atan::atan2_seeded_dx(seed, y, x)
        } else {
            L::splat(0.0)
        };
        (dy, dx)
    }

    #[inline(always)]
    fn pair_f64<
        L: LaneOps<Elem = f64> + crate::ops::shared::lanes::WideLanes,
        const LEFT: bool,
        const RIGHT: bool,
    >(
        self,
        seed: L,
        y: L,
        x: L,
    ) -> (L, L) {
        if LEFT && RIGHT {
            return super::math::seeded_both(seed, y, x);
        }

        let dy = if LEFT {
            super::math::seeded::<true, L>(seed, y, x)
        } else {
            <L as LaneOps>::splat(0.0)
        };
        let dx = if RIGHT {
            super::math::seeded::<false, L>(seed, y, x)
        } else {
            <L as LaneOps>::splat(0.0)
        };
        (dy, dx)
    }

    #[inline(always)]
    fn pair_half<H: Half, L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        y: L,
        x: L,
    ) -> (L, L) {
        self.pair_f32::<L, LEFT, RIGHT>(seed, y, x)
    }
}

impl Differentiation for Atan2 {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: save_both,
        vjp: atan2_requested,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, MISSING))?;
        let y = saved[0].tensor()?;
        let x = saved[1].tensor()?;

        let (dy, dx) = slots(
            (seed, &y, &x),
            PairDemand {
                left: true,
                right: true,
            },
        )?
        .both();
        Ok(vec![sum_to(&dy, y.shape())?, sum_to(&dx, x.shape())?])
    }
}

fn atan2_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, MISSING))?;
    let y = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, MISSING))?
        .tensor()?;
    let x = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, MISSING))?
        .tensor()?;

    let demand = PairDemand {
        left: request.demand().contains(0),
        right: request.demand().contains(1),
    };

    if !demand.left && !demand.right {
        return Ok(vec![]);
    }

    let slots = slots((seed, &y, &x), demand)?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    match slots {
        PairGradients::Both(dy, dx) => {
            gradients.push(reduced(0, dy, y.shape())?);
            gradients.push(reduced(1, dx, x.shape())?);
        }
        PairGradients::Left(dy) => gradients.push(reduced(0, dy, y.shape())?),
        PairGradients::Right(dx) => gradients.push(reduced(1, dx, x.shape())?),
    }

    Ok(gradients)
}

fn slots(
    operands: (&Tensor, &Tensor, &Tensor),
    demand: PairDemand,
) -> Result<PairGradients, TensorError> {
    fused_pair_dtyped(Atan2Slots, demand, operands)
}

fn reduced(
    ordinal: usize,
    gradient: Tensor,
    shape: &[usize],
) -> Result<InputGradient, TensorError> {
    Ok(InputGradient {
        input_ordinal: ordinal,
        gradient: sum_to(&gradient, shape)?,
    })
}
