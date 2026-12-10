//! Probability-target and class-weight derivatives of the composite loss.

use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::cross_entropy::{CrossEntropyOptions, LossReduction, operand};
use crate::{ErrorKind, ReduceOptions, Tensor, TensorError};

/// Only the opposite operand's values are needed by each product derivative.
pub(in crate::ops::cross_entropy) fn requested(
    options: CrossEntropyOptions,
    request: RequestedVjp<'_>,
    source: &Tensor,
) -> Result<Vec<InputGradient>, TensorError> {
    let demand = request.demand();
    if !demand.contains(1) && !demand.contains(2) {
        return Ok(Vec::new());
    }

    let find = |ordinal| {
        request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::gradient("cross_entropy save is missing"))?
            .tensor()
    };

    let target = if demand.contains(2) {
        Some(find(1)?)
    } else {
        None
    };

    let weight = if demand.contains(1) {
        request
            .saved(SavedOrigin::input(2))
            .map(SavedValue::tensor)
            .transpose()?
    } else {
        None
    };

    let seed = request.cotangents().first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "cross_entropy cotangent is missing")
    })?;

    gradients(
        options,
        seed,
        (source, target.as_ref(), weight.as_ref()),
        (demand.contains(1), demand.contains(2)),
    )
}

#[allow(clippy::too_many_arguments)] // Options, seed, product operands and requested inputs.
pub(in crate::ops::cross_entropy) fn gradients(
    options: CrossEntropyOptions,
    seed: &Tensor,
    (source, target, weight): (&Tensor, Option<&Tensor>, Option<&Tensor>),
    (target_demand, weight_demand): (bool, bool),
) -> Result<Vec<InputGradient>, TensorError> {
    let class_axis = usize::from(source.rank() > 1);
    let classes = source.shape()[class_axis];
    let log_probability = source.log_softmax(class_axis as isize)?;

    // Follow the composite's reverse order: divide, negate, broadcast, then products.
    // In particular, each half product publishes before the next operation reads it.
    let scale = if options.reduction() == LossReduction::Mean && source.numel() != 0 {
        seed.div_scalar((source.numel() / operand::class_count(source.shape())) as f64)?
    } else {
        seed.detach()
    }
    .neg()?;
    let scale = if options.reduction() == LossReduction::None {
        scale.unsqueeze(class_axis as isize)?
    } else {
        scale
    };

    let mut result = Vec::with_capacity(usize::from(target_demand) + usize::from(weight_demand));
    if target_demand {
        let factor = if let Some(weight) = weight {
            let mut broadcast = weight.detach();
            if class_axis == 1 {
                broadcast = broadcast.unsqueeze(0)?;
                for _ in 2..source.rank() {
                    broadcast = broadcast.unsqueeze(-1)?;
                }
            }
            scale.mul(&broadcast)?
        } else {
            scale.detach()
        };

        let mut gradient = factor.mul(&log_probability)?;
        if options.label_smoothing() > 0.0 {
            gradient = gradient.mul_scalar(1.0 - options.label_smoothing())?;
        }

        result.push(InputGradient {
            input_ordinal: 1,
            gradient,
        });
    }

    if weight_demand {
        let target = target.expect("weight derivative retains probability targets");
        let target = if options.label_smoothing() > 0.0 {
            target
                .mul_scalar(1.0 - options.label_smoothing())?
                .add_scalar(options.label_smoothing() / classes as f64)?
        } else {
            target.detach()
        };

        let product = log_probability.mul(&target)?;
        let contribution = scale.mul(&product)?;
        let axes: Vec<isize> = (0..source.rank())
            .filter(|&axis| axis != class_axis)
            .map(|axis| axis as isize)
            .collect();

        let gradient = if axes.is_empty() {
            contribution
        } else {
            contribution.sum_dims(&ReduceOptions::new(axes, false))?
        };

        result.push(InputGradient {
            input_ordinal: 2,
            gradient,
        });
    }

    Ok(result)
}
