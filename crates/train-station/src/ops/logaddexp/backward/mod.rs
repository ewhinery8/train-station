//! `logaddexp` VJP. Logistic weights, then canonical unbroadcast.

use crate::error::TensorError;
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, RequestedVjp, SaveRequirements, SaveSet, SavedValue,
};
use crate::ops::shared::bodies::{BinaryBody, TernaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::logaddexp::{logaddexp_left_gradient, logaddexp_right_gradient};
use crate::ops::shared::pair_vjp::{Dtyped, full_pair, requested_pair, save_both};
use crate::tensor::Tensor;

use super::LogAddExp;
pub(super) mod complex_vjp;

#[derive(Clone, Copy)]
struct LeftWeight;

impl TernaryBody for LeftWeight {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L {
        logaddexp_left_gradient(seed, left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, seed: L, left: L, right: L) -> L {
        seed.mul(L::run_binary(Weight, left, right))
    }
}

#[derive(Clone, Copy)]
struct RightWeight;

impl TernaryBody for RightWeight {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L {
        logaddexp_right_gradient(seed, left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, seed: L, left: L, right: L) -> L {
        seed.mul(L::run_binary(Weight, right, left))
    }
}

#[derive(Clone, Copy)]
struct Weight;

impl BinaryBody for Weight {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        logaddexp_left_gradient(L::splat(1.0), left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        crate::ops::shared::math::logaddexp::logaddexp_weight_f64(left, right)
    }
}

impl Differentiation for LogAddExp {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: save_both,
        vjp: logaddexp_requested,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if self::complex_vjp::is_complex(saved) {
            return self::complex_vjp::pair(saved, cotangents);
        }
        full_pair(
            saved,
            cotangents,
            "logaddexp cotangent is missing",
            Dtyped(LeftWeight),
            Dtyped(RightWeight),
        )
    }
}

fn logaddexp_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
    if request
        .saved(crate::gradtrack::SavedOrigin::input(0))
        .is_some_and(|saved| crate::ops::shared::complex::dtype(saved.dtype()).is_some())
    {
        return self::complex_vjp::requested(request);
    }
    requested_pair(
        request,
        "logaddexp cotangent is missing",
        Dtyped(LeftWeight),
        Dtyped(RightWeight),
    )
}
