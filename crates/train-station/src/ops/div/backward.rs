//! Div VJP. Legacy and requested paths share `sum_to_div` / `sum_to_div_right`.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to_div,
    sum_to_div_right,
};
use crate::ops::shared::original_scalar;
use crate::tensor::Tensor;

use super::Div;

impl Differentiation for Div {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: div_save,
        vjp: div_requested,
    });

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::gradtrack::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        request.map(|ordinal| {
            let right = request.tensor(crate::gradtrack::SavedOrigin::input(1))?;
            let part = if ordinal == 0 {
                gy.div(&crate::gradtrack::higher::conjugate(&right)?)?
            } else {
                let left = request.tensor(crate::gradtrack::SavedOrigin::input(0))?;
                crate::gradtrack::higher::negate(gy)?.mul(&crate::gradtrack::higher::conjugate(
                    &left.div(&right)?.div(&right)?,
                )?)?
            };
            let reduced = crate::gradtrack::higher::sum_to(&part, request.input_shape(ordinal)?)?;

            // Only the operand's dtype is needed, and its save may be metadata-only.
            let operand = request
                .saved(crate::gradtrack::SavedOrigin::input(ordinal))
                .ok_or_else(|| {
                    TensorError::new(
                        ErrorKind::Gradient,
                        "higher-order input metadata is missing",
                    )
                })?;
            original_scalar::in_operand_dtype(reduced, operand.dtype())
        })
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "div cotangent is missing"))?;
        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;

        if original_scalar::is_pair(saved[0].dtype(), saved[1].dtype()) {
            return Ok(vec![
                original_scalar::reduce(
                    &pair_dividend_part(gy, &right)?,
                    left.shape(),
                    saved[0].dtype(),
                )?,
                original_scalar::reduce(
                    &pair_divisor_part(gy, &left, &right)?,
                    right.shape(),
                    saved[1].dtype(),
                )?,
            ]);
        }

        // Preserve LibTorch's derivative evaluation order: form
        // `(left / right) / right` then multiply by the negated seed, including
        // the component IEEE results for complex zero divisors.
        Ok(vec![
            sum_to_div(gy, &right, left.shape())?,
            sum_to_div_right(gy, &left, &right, right.shape())?,
        ])
    }
}

fn div_save(_attributes: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    let left = demand.contains(0);
    let right = demand.contains(1);

    match origin.ordinal() {
        0 if right => SaveKind::Tensor,
        0 if left => SaveKind::Layout,
        1 if left || right => SaveKind::Tensor,
        _ => SaveKind::None,
    }
}

fn div_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "div cotangent is missing"))?;
    let dividend = request.saved(SavedOrigin::input(0));
    let divisor = request.saved(SavedOrigin::input(1));
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let divisor_save = divisor
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "div divisor is missing"))?;
        let dividend_save = dividend
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "div dividend is missing"))?;
        let is_pair = original_scalar::is_pair(dividend_save.dtype(), divisor_save.dtype());

        let gradient = if ordinal == 0 {
            let shape = dividend_save.layout().shape();
            if is_pair {
                let part = pair_dividend_part(gy, &divisor_save.tensor()?)?;
                original_scalar::reduce(&part, shape, dividend_save.dtype())?
            } else {
                sum_to_div(gy, &divisor_save.tensor()?, shape)?
            }
        } else {
            let left = dividend_save.tensor()?;
            let right = divisor_save.tensor()?;
            let shape = right.layout().shape();
            if is_pair {
                let part = pair_divisor_part(gy, &left, &right)?;
                original_scalar::reduce(&part, shape, divisor_save.dtype())?
            } else {
                sum_to_div_right(gy, &left, &right, shape)?
            }
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

/// The seed over the original divisor, rounded to the half (`div_tensor_self_backward`).
fn pair_dividend_part(gy: &Tensor, divisor: &Tensor) -> Result<Tensor, TensorError> {
    gy.div(divisor)
}

/// `-seed * ((dividend / divisor) / divisor)`, each step a half tensor
/// (`div_tensor_other_backward`).
fn pair_divisor_part(
    gy: &Tensor,
    dividend: &Tensor,
    divisor: &Tensor,
) -> Result<Tensor, TensorError> {
    crate::gradtrack::higher::negate(gy)?.mul(&dividend.div(divisor)?.div(divisor)?)
}
