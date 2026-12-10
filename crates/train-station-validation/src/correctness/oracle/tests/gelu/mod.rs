//! GELU evidence: the independent oracle against 60-digit Decimal rows,
//! the real score gates against the cancelled `1 + tanh(u)` / `1 + erf(x / sqrt2)`
//! form, and the negative tail, the wrong-zero thresholds and the derivative's zero
//! crossing swept through the public Tensor API on every ISA.
//!
//! `TS28_SWEEP_STRIDE=1` runs the dense tail sweep at full density for closing evidence.

mod decimal_rows;
mod f64_decimal;
mod f64_erf_rows;
mod f64_tanh_rows;
mod sweeps;

use train_station::GeluApproximation;

use super::super::{evaluate_forward, evaluate_vjp};

/// Forward ULP limit of the step contract (the gate in `score_elementwise`).
const FORWARD_MAX_ULP: u32 = 1;

#[derive(Clone, Copy)]
struct Kind {
    name: &'static str,
    approximate: GeluApproximation,
    attributes: [u8; 1],
    forward: usize,
    gradient: usize,
}

const KINDS: [Kind; 2] = [
    Kind {
        name: "tanh",
        approximate: GeluApproximation::Tanh,
        attributes: [1],
        forward: 1,
        gradient: 3,
    },
    Kind {
        name: "erf",
        approximate: GeluApproximation::Erf,
        attributes: [0],
        forward: 2,
        gradient: 4,
    },
];
fn oracle_forward(kind: Kind, inputs: &[f32]) -> Vec<f64> {
    evaluate_forward(
        "gelu",
        &[inputs.to_vec()],
        &[vec![inputs.len()]],
        &kind.attributes,
    )
    .expect("gelu forward oracle")
    .values
}

fn oracle_gradient(kind: Kind, inputs: &[f32], seeds: &[f32]) -> Vec<f64> {
    evaluate_vjp(
        "gelu",
        &[inputs.to_vec()],
        &[vec![inputs.len()]],
        seeds,
        &kind.attributes,
    )
    .expect("gelu VJP oracle")
    .swap_remove(0)
}
