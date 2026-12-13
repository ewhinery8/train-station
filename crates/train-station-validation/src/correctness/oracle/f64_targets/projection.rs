//! Linear targets reuse the independent dot oracle with weight's logical transpose.

use super::{Target, WideOperand, matmul_targets, non_finite};

pub(super) fn targets(operands: &[WideOperand]) -> Option<Vec<Target>> {
    let [input, weight, rest @ ..] = operands else {
        return None;
    };

    if rest.len() > 1 || input.shape.is_empty() || !matches!(weight.shape.len(), 1 | 2) {
        return None;
    }

    let depth = *input.shape.last()?;
    let columns = if weight.shape.len() == 1 {
        1
    } else {
        weight.shape[0]
    };

    if *weight.shape.last()? != depth {
        return None;
    }

    let right = if weight.shape.len() == 1 {
        weight.clone()
    } else {
        WideOperand {
            shape: vec![depth, columns],
            values: (0..depth)
                .flat_map(|k| (0..columns).map(move |column| weight.values[column * depth + k]))
                .collect(),
            wide: weight.wide,
        }
    };

    let mut targets = matmul_targets(&[input.clone(), right])?;

    if let Some(bias) = rest.first() {
        if !(bias.shape.is_empty() || (weight.shape.len() == 2 && bias.shape == [columns])) {
            return None;
        }

        for (index, target) in targets.iter_mut().enumerate() {
            let value = bias.values[if bias.shape.is_empty() {
                0
            } else {
                index % columns
            }];
            *target = add_bias(
                *target,
                value,
                depth == 0
                    && weight.shape.len() == 2
                    && (input.shape.len() == 2 || bias.shape.len() == 1),
            );
        }
    }

    Some(targets)
}

fn add_bias(target: Target, value: f64, copied: bool) -> Target {
    if copied {
        return Target::Bits(value.to_bits());
    }
    if let Some(class) = non_finite(value) {
        let product = match target {
            Target::Bits(bits) => f64::from_bits(bits),
            Target::Class(super::NonFinite::PosInf) => f64::INFINITY,
            Target::Class(super::NonFinite::NegInf) => f64::NEG_INFINITY,
            Target::Class(super::NonFinite::Nan) => f64::NAN,
            _ => 0.0,
        };
        return Target::Class(non_finite(product + value).unwrap_or(class));
    }

    match target {
        Target::Bits(bits) => Target::Bits((f64::from_bits(bits) + value).to_bits()),
        Target::Bounded {
            exact,
            abs_sum,
            depth,
            f32_depth,
        } => Target::Bounded {
            exact: exact.add_f64(value),
            abs_sum: abs_sum + value.abs(),
            depth: depth + 1,
            f32_depth,
        },
        other => other,
    }
}
