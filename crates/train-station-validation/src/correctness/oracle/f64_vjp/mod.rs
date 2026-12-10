//! Expected F64 gradients for the F64 seed set, per input slot, in double-double.
//!
//! The candidate rounds each per-element partial once or a few times (F64 `mul`, `div`)
//! and then reduces it over the broadcast axes with the canonical tree, so a gradient is
//! scored against the exact value with the reduction depth plus the partial's roundings.

use super::f64_targets::{
    BinaryKind, Target, WideOperand, narrowed_scalar, rounded_to_f32, widen_targets,
};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::{MatmulGeometry, for_each_broadcast};

mod accumulator;
mod pointwise;
mod pow;
mod projection;
#[cfg(test)]
mod tests;
mod unary;

use self::accumulator::Accumulator;
pub(super) use self::unary::gradient_target;
use self::unary::{exp_vjp, inverse_hyper_vjp, log_vjp, root_trig_vjp, sign_class_vjp, square_vjp};

/// Targets of one input slot in the operand's logical row-major order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SlotTargets {
    pub targets: Vec<Target>,
    /// The slot stores F32, so its gradient is narrowed once more.
    pub narrow: bool,
}

fn all_finite(operands: &[WideOperand], seed: &[f64]) -> bool {
    operands
        .iter()
        .flat_map(|operand| operand.values.iter())
        .chain(seed)
        .all(|value| value.is_finite())
}

/// Gradient targets of one binary elementwise operation.
fn binary_vjp(kind: BinaryKind, operands: &[WideOperand], seed: &[f64]) -> Vec<SlotTargets> {
    let scalar = narrowed_scalar(operands);
    if let Some(scalar) = scalar {
        // The F32 cotangent arrives as F32 values, and the scalar rounds to F32.
        let rounded: Vec<f64> = seed
            .iter()
            .map(|&seed_value| f64::from(seed_value as f32))
            .collect();
        return binary_vjp_narrowed(kind, &rounded_to_f32(operands, scalar), (scalar, &rounded));
    }

    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let (left, right) = (&operands[0].values, &operands[1].values);
    let mut ga = Accumulator::new(left.len());
    let mut gb = Accumulator::new(right.len());

    for_each_broadcast(&shapes, |out, li, ri| {
        let (left_value, right_value, seed_value) = (left[li], right[ri], seed[out]);
        match kind {
            BinaryKind::Add => {
                ga.add_exact(li, seed_value);
                gb.add_exact(ri, seed_value);
            }
            BinaryKind::Sub => {
                ga.add_exact(li, seed_value);
                gb.add_exact(ri, -seed_value);
            }
            BinaryKind::Mul => {
                ga.add(li, DoubleDouble::two_prod(seed_value, right_value));
                gb.add(ri, DoubleDouble::two_prod(seed_value, left_value));
            }
            BinaryKind::Div => {
                ga.add(li, DoubleDouble::from_f64(seed_value).div_f64(right_value));
                gb.add(
                    ri,
                    DoubleDouble::two_prod(seed_value, left_value)
                        .div_f64(right_value)
                        .div_f64(right_value)
                        .neg(),
                );
            }
        }
    });

    let roundings = match kind {
        BinaryKind::Add | BinaryKind::Sub => 0,
        BinaryKind::Mul => 1,
        BinaryKind::Div => 4,
    };

    vec![
        SlotTargets {
            targets: ga.targets(roundings, !operands[0].wide),
            narrow: !operands[0].wide,
        },
        SlotTargets {
            targets: gb.targets(roundings, !operands[1].wide),
            narrow: !operands[1].wide,
        },
    ]
}

/// Gradient targets of a binary operation on an F32 vector and an F64 scalar rounded to F32: the
/// vector's gradient is an F32 slot, the scalar's is the F32 sum widened to F64.
fn binary_vjp_narrowed(
    kind: BinaryKind,
    operands: &[WideOperand],
    scalar: (usize, &[f64]),
) -> Vec<SlotTargets> {
    let (scalar, seed) = scalar;
    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let (left, right) = (&operands[0].values, &operands[1].values);
    let mut ga = Accumulator::new(left.len());
    let mut gb = Accumulator::new(right.len());

    for_each_broadcast(&shapes, |out, li, ri| {
        let (left_value, right_value, seed_value) = (left[li], right[ri], seed[out]);
        match kind {
            BinaryKind::Add => {
                ga.add_exact(li, seed_value);
                gb.add_exact(ri, seed_value);
            }
            BinaryKind::Sub => {
                ga.add_exact(li, seed_value);
                gb.add_exact(ri, -seed_value);
            }
            BinaryKind::Mul => {
                ga.add(li, DoubleDouble::two_prod(seed_value, right_value));
                gb.add(ri, DoubleDouble::two_prod(seed_value, left_value));
            }
            BinaryKind::Div => {
                ga.add(li, DoubleDouble::from_f64(seed_value).div_f64(right_value));
                gb.add(
                    ri,
                    DoubleDouble::two_prod(seed_value, left_value)
                        .div_f64(right_value)
                        .div_f64(right_value)
                        .neg(),
                );
            }
        }
    });

    let roundings = match kind {
        BinaryKind::Add | BinaryKind::Sub => 0,
        BinaryKind::Mul => 1,
        BinaryKind::Div => 4,
    };

    let slot = |accumulator: &Accumulator, is_scalar: bool| {
        if is_scalar {
            SlotTargets {
                targets: accumulator.targets_f32_math(roundings),
                narrow: false,
            }
        } else {
            SlotTargets {
                targets: accumulator.targets(roundings, true),
                narrow: true,
            }
        }
    };

    vec![slot(&ga, scalar == 0), slot(&gb, scalar == 1)]
}

fn sum_vjp(operand: &WideOperand, seed: &[f64]) -> Vec<SlotTargets> {
    // d/dx sum(x) is the seed scalar at every element, passed through exactly.
    let value = seed.first().copied().unwrap_or(0.0);
    let target = if operand.wide {
        Target::Bits(value.to_bits())
    } else {
        Target::Narrow(value)
    };

    vec![SlotTargets {
        targets: vec![target; operand.values.len()],
        narrow: !operand.wide,
    }]
}

fn matmul_vjp(operands: &[WideOperand], seed: &[f64]) -> Option<Vec<SlotTargets>> {
    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let geometry = MatmulGeometry::new(&shapes)?;
    let (left, right) = (&operands[0].values, &operands[1].values);

    if !geometry.fits(left.len(), right.len()) {
        return None;
    }

    let (rows, k, n) = (geometry.rows, geometry.depth, geometry.columns);
    let mut ga = Accumulator::new(left.len());
    let mut gb = Accumulator::new(right.len());

    for batch in 0..geometry.batch_count() {
        let (lo, ro) = geometry.offsets(batch);
        let base = batch * rows * n;
        for row in 0..rows {
            for depth in 0..k {
                let mut dot = DoubleDouble::zero();
                let mut magnitude = DoubleDouble::zero();

                for column in 0..n {
                    let seed_value = seed[base + row * n + column];
                    let right_value = right[ro + depth * n + column];
                    dot = dot.add_product(seed_value, right_value);
                    magnitude = magnitude.add_product(seed_value.abs(), right_value.abs());
                }

                ga.add_with_magnitude(lo + row * k + depth, dot, magnitude, n);
            }
        }

        for depth in 0..k {
            for column in 0..n {
                let mut dot = DoubleDouble::zero();
                let mut magnitude = DoubleDouble::zero();

                for row in 0..rows {
                    let left_value = left[lo + row * k + depth];
                    let seed_value = seed[base + row * n + column];
                    dot = dot.add_product(left_value, seed_value);
                    magnitude = magnitude.add_product(left_value.abs(), seed_value.abs());
                }

                gb.add_with_magnitude(ro + depth * n + column, dot, magnitude, rows);
            }
        }
    }

    let contractions = (n as u64, rows as u64);
    Some(vec![
        SlotTargets {
            targets: ga.contraction_targets(contractions.0, !operands[0].wide),
            narrow: !operands[0].wide,
        },
        SlotTargets {
            targets: gb.contraction_targets(contractions.1, !operands[1].wide),
            narrow: !operands[1].wide,
        },
    ])
}

/// [`vjp_targets`] for a case whose attributes select the form.
pub(crate) fn vjp_targets_with(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    if family == "scaled_dot_product_attention_f64" {
        return super::f64_targets::attention::vjp(operands, seed, attributes);
    }
    if family == "cross_entropy_f64" {
        return super::f64_targets::cross_entropy::vjp(operands, seed, attributes);
    }
    if matches!(family, "layer_norm_f64" | "rms_norm_f64") {
        return super::f64_targets::normalization::vjp(family, operands, seed, attributes);
    }
    if matches!(family, "softmax_f64" | "log_softmax_f64") {
        return super::f64_targets::softmax::vjp(family, operands, seed, attributes);
    }
    if family == "logsumexp_f64" {
        return super::f64_targets::logsumexp::vjp(operands, seed, attributes);
    }
    if family == "norm_f64" {
        return super::f64_targets::norm::vjp(operands, seed, attributes);
    }
    if matches!(family, "var_f64" | "std_f64") {
        return super::f64_targets::moment::vjp(family, operands, seed, attributes);
    }
    if matches!(family, "pow_f64" | "pow_scalar_f64") {
        return pow::targets(family, operands, seed, attributes);
    }

    if family == "leaky_relu_f64" && attributes.len() == 8 {
        let slope = super::f64_targets::activation::wide_slope(attributes)?;
        return (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| {
            vec![SlotTargets {
                targets: operands[0]
                    .values
                    .iter()
                    .zip(seed)
                    .map(|(&value, &gradient)| {
                        super::f64_targets::activation::exact_target(if value > 0.0 {
                            gradient
                        } else {
                            gradient * slope
                        })
                    })
                    .collect(),
                narrow: false,
            }]
        });
    }

    if super::f64_attr::is_attribute_family(family) {
        return (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| super::f64_attr::attribute_vjp(family, &operands[0], seed, attributes));
    }

    vjp_targets(family, operands, seed)
}

/// Gradient targets per fixture input for one family, or `None` when the family is not
/// differentiated here or the inputs hold non-finite values.
pub(crate) fn vjp_targets(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
) -> Option<Vec<SlotTargets>> {
    if matches!(
        family,
        "atan2_f64" | "logaddexp_f64" | "maximum_f64" | "minimum_f64"
    ) {
        return pointwise::targets(family, operands, seed);
    }
    if family == "pow_f64" {
        return pow::targets(family, operands, seed, &[]);
    }

    if let Some(kind) = BinaryKind::of(family) {
        // A nonfinite seed or operand of `add` and `sub` is scored when every operand element
        // receives exactly one partial (a pass-through of the seed, bit for bit, or its negation):
        // a reduction over a broadcast axis could sum opposite infinities and is not modeled.
        let passthrough_only = matches!(kind, BinaryKind::Add | BinaryKind::Sub)
            && operands
                .iter()
                .all(|operand| operand.values.len() == seed.len());

        if operands.len() != 2 || !(passthrough_only || all_finite(operands, seed)) {
            return None;
        }

        let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
        let out: usize = super::eval_broadcast::broadcast_shape(&shapes)
            .iter()
            .product();

        return (seed.len() == out).then(|| binary_vjp(kind, operands, seed));
    }

    match family {
        // The cotangent of an exact sign-class operation is a product by `sign(x)`, a negation or
        // zero: bit-exact for any finite seed whatever the input (infinite, NaN or a signed zero).
        "abs_f64" | "neg_f64" | "sign_f64" => (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| sign_class_vjp(family, &operands[0], seed)),
        "exp_f64" | "exp2_f64" | "expm1_f64" => (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| exp_vjp(family, &operands[0], seed)),
        "log_f64" | "log2_f64" | "log10_f64" | "log1p_f64" => (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| log_vjp(family, &operands[0], seed)),
        "sqrt_f64" | "rsqrt_f64" | "reciprocal_f64" | "sin_f64" | "cos_f64" | "tan_f64" => {
            (operands.len() == 1
                && seed.iter().all(|value| value.is_finite())
                && seed.len() == operands[0].values.len())
            .then(|| root_trig_vjp(family, &operands[0], seed))
        }
        "asin_f64" | "acos_f64" | "atan_f64" | "sinh_f64" | "cosh_f64" | "tanh_f64"
        | "asinh_f64" | "acosh_f64" | "atanh_f64" => (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| inverse_hyper_vjp(family, &operands[0], seed)),
        "erf_f64" | "erfc_f64" | "sigmoid_f64" | "silu_f64" | "relu_f64" => (operands.len() == 1
            && seed.iter().all(|value| value.is_finite())
            && seed.len() == operands[0].values.len())
        .then(|| super::f64_activation::activation_vjp(family, &operands[0], seed)),
        "square_f64" => (operands.len() == 1
            && all_finite(operands, seed)
            && seed.len() == operands[0].values.len())
        .then(|| square_vjp(&operands[0], seed)),
        "sum_f64" => (operands.len() == 1 && seed.len() == 1).then(|| sum_vjp(&operands[0], seed)),
        "matmul_f64" | "bmm_f64" => (operands.len() == 2 && all_finite(operands, seed))
            .then(|| matmul_vjp(operands, seed))
            .flatten(),
        "linear_f64" => all_finite(operands, seed)
            .then(|| projection::targets(operands, seed))
            .flatten(),
        // `contiguous` of the source: its cotangent returns bit for bit; the destination has none.
        "copy_f64" => (operands.len() == 2 && seed.len() == operands[1].values.len()).then(|| {
            vec![
                SlotTargets {
                    targets: Vec::new(),
                    narrow: false,
                },
                SlotTargets {
                    targets: seed
                        .iter()
                        .map(|seed_value| Target::Bits(seed_value.to_bits()))
                        .collect(),
                    narrow: false,
                },
            ]
        }),
        "cast_f32_to_f64" => {
            (operands.len() == 1 && seed.len() == operands[0].values.len()).then(|| {
                vec![SlotTargets {
                    targets: seed
                        .iter()
                        .map(|&seed_value| Target::Narrow(seed_value))
                        .collect(),
                    narrow: true,
                }]
            })
        }
        "cast_f64_to_f32" => {
            (operands.len() == 1 && seed.len() == operands[0].values.len()).then(|| {
                let seed_operand = WideOperand {
                    shape: operands[0].shape.clone(),
                    values: seed.to_vec(),
                    wide: false,
                };
                vec![SlotTargets {
                    targets: widen_targets(&seed_operand),
                    narrow: false,
                }]
            })
        }
        _ => None,
    }
}
