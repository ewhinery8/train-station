//! Real-power targets from independent logarithm/exponential enclosures.

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::for_each_broadcast;
use crate::correctness::oracle::pow_base_model::real_pow_enclosure;

pub(crate) fn scalar_exponent(attributes: &[u8]) -> Option<f64> {
    match attributes.len() {
        4 => Some(f64::from(f32::from_le_bytes(attributes.try_into().ok()?))),
        8 => Some(f64::from_le_bytes(attributes.try_into().ok()?)),
        _ => None,
    }
}

/// Declared overload targets, including staged shortcuts; not always mathematical power.
/// The reciprocal-square overflow exception has an exact F64 compatibility certificate.
pub(crate) fn enclosure(base: f64, exponent: f64, scalar: bool) -> [f64; 2] {
    if scalar {
        // Unlike the tensor identity, scalar libm retains the signaling-NaN invalid class.
        if exponent.is_nan() && exponent.to_bits() & (1 << 51) == 0 {
            return [f64::NAN; 2];
        }

        let specialized = match exponent {
            1.0 => Some(base),
            -1.0 => Some(1.0 / base),
            -2.0 => Some(1.0 / (base * base)),
            0.5 if base <= 0.0 => Some(if base == 0.0 { base } else { f64::NAN }),
            -0.5 if base <= 0.0 => Some(if base == 0.0 { 1.0 / base } else { f64::NAN }),
            _ => None,
        };
        if let Some(value) = specialized {
            return [value; 2];
        }
    }

    real_pow_enclosure(base, exponent)
}

fn target(base: f64, exponent: f64, scalar: bool) -> Target {
    let [low, high] = enclosure(base, exponent, scalar);

    if let Some(class) = non_finite(low) {
        return Target::Class(class);
    }
    if low == 0.0 && high == 0.0 {
        return Target::Bits(low.to_bits());
    }

    // Eight roundings cover both rounded enclosure endpoints (radius 2^-60), libm's
    // final rounding and the scalar overload's two-multiply integer shortcuts.
    Target::Bounded {
        exact: DoubleDouble::from_f64(low),
        abs_sum: low.abs().max(high.abs()).max(f64::MIN_POSITIVE),
        depth: 8,
        f32_depth: 0,
    }
}

pub(super) fn targets(
    family: &str,
    operands: &[WideOperand],
    attributes: &[u8],
) -> Option<ForwardTargets> {
    let targets = match family {
        "pow_f64" if operands.len() == 2 => {
            let shapes = operands
                .iter()
                .map(|input| input.shape.clone())
                .collect::<Vec<_>>();
            let mut targets = Vec::new();

            for_each_broadcast(&shapes, |_, left, right| {
                targets.push(target(
                    operands[0].values[left],
                    operands[1].values[right],
                    false,
                ));
            });

            targets
        }
        "pow_scalar_f64" if operands.len() == 1 => {
            let exponent = scalar_exponent(attributes)?;
            operands[0]
                .values
                .iter()
                .map(|&base| target(base, exponent, true))
                .collect()
        }
        _ => return None,
    };

    Some(ForwardTargets {
        targets,
        narrow: false,
    })
}
