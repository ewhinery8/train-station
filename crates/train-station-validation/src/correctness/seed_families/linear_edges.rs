//! `linear` IEEE, rank, bias, empty-contraction and requested-demand edge cases: the
//! table of `edge_matrix::LINEAR_EDGES` and `LINEAR_ERRORS` built into fixtures. The default
//! family keeps its `matrix`, `matrix_bias`, `scalar_bias`, `vector_weight`, `scalar_out`,
//! `features`, `empty_batch`, `empty_k`, tile, single-demand, strided and shared rows.

use super::spec;
use crate::contract::{LinearValidation, ValidationOperation};
use crate::correctness::CheckKind;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::edge_matrix;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::seed_families::edges::push_orders;
use crate::correctness::seed_families::projection::{fixture2, fixture3, seq};
use crate::{Fixture, ValidationError};

const PATH: &str = "linear_cpu_scalar";
const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

/// One tensor of a fixture: its shape, values and whether it is a gradient leaf.
type Operand<'a> = (&'a [usize], Vec<f32>, bool);

/// The fixture and the cotangent of one scenario.
struct Scenario {
    fixture: Fixture,
    seed: Vec<f32>,
}

fn outputs(input: &[usize], weight: &[usize]) -> usize {
    let prefix: usize = input[..input.len() - 1].iter().product();
    if weight.len() == 1 {
        prefix
    } else {
        prefix * weight[0]
    }
}

/// An empty contraction against a `[3, 0]` weight with a `-0` bias.
fn k0(input: &[usize], bias: &[usize], outputs: usize) -> Result<Scenario, ValidationError> {
    triple(
        (
            (input, Vec::new(), true),
            (&[3, 0], Vec::new(), true),
            (bias, vec![-0.0; shape_numel(bias).max(1)], true),
        ),
        seq(outputs, 0.2),
    )
}

/// Three operands with distinct, signed, finite values.
fn finite_triple(shapes: [&[usize]; 3], tracked: [bool; 3]) -> Result<Scenario, ValidationError> {
    let [input, weight, bias] = shapes;
    let operands = (
        (input, seq(shape_numel(input), 0.5), tracked[0]),
        (weight, seq(shape_numel(weight), -0.25), tracked[1]),
        (bias, seq(shape_numel(bias).max(1), 0.3), tracked[2]),
    );
    triple(operands, seq(outputs(input, weight), 0.2))
}

fn triple(
    (input, weight, bias): (Operand, Operand, Operand),
    seed: Vec<f32>,
) -> Result<Scenario, ValidationError> {
    Ok(Scenario {
        fixture: fixture3(
            ("input", input.0, &input.1, input.2),
            ("weight", weight.0, &weight.1, weight.2),
            ("bias", bias.0, &bias.1, bias.2),
        )?,
        seed,
    })
}

fn scenario(name: &str) -> Result<Scenario, ValidationError> {
    let all = [true; 3];
    match name {
        // A NaN and both infinities in the input beside zero weights: inf * 0 is NaN.
        "nonfinite_input" => triple(
            (
                (&[2, 3], vec![NAN, 1.0, 0.0, INF, -INF, 2.0], true),
                (&[2, 3], vec![0.5, -1.0, 2.0, 1.0, 0.0, -0.5], true),
                (&[2], vec![0.25, -0.5], true),
            ),
            vec![1.0, -0.5, 0.25, 2.0],
        ),
        "nonfinite_weight_bias" => triple(
            (
                (&[2, 3], vec![1.0, 0.0, -2.0, 0.5, 1.5, 0.0], false),
                (&[2, 3], vec![INF, 1.0, 0.0, NAN, -INF, 2.0], false),
                (&[2], vec![-INF, NAN], false),
            ),
            Vec::new(),
        ),
        // +inf and -inf meet in the chain, and in the bias add.
        "opposite_infinities" => triple(
            (
                (&[2, 2], vec![INF, INF, 1.0, 1.0], false),
                (&[2, 2], vec![1.0, -1.0, 1.0, 1.0], false),
                (&[2], vec![0.0, -INF], false),
            ),
            Vec::new(),
        ),
        "signed_zero" => triple(
            (
                (&[2, 2], vec![-0.0, 0.0, -0.0, -0.0], false),
                (&[2, 2], vec![1.0, 1.0, -1.0, 1.0], false),
                (&[2], vec![-0.0, 0.0], false),
            ),
            Vec::new(),
        ),
        // LibTorch copies a bias it fuses into `addmm` (rank-2 input, or a contiguous vector bias
        // beside a contiguous input), so `-0` stays `-0` over an empty contraction; any other
        // form adds it to the `+0` of an empty `matmul`.
        "k0_negative_zero_bias" => k0(&[2, 0], &[3], 6),
        "k0_negative_zero_scalar_bias" => k0(&[2, 0], &[], 6),
        "k0_rank3_negative_zero_bias" => k0(&[2, 2, 0], &[3], 12),
        "k0_rank3_negative_zero_scalar_bias" => k0(&[2, 2, 0], &[], 12),
        "k0_rank1_negative_zero_bias" => k0(&[0], &[3], 3),
        // Rank 3: a rank-2 input with a bias routes through `addmm`, which refuses a vector weight.
        "k0_scalar_bias_vector_weight" => triple(
            (
                (&[3, 2, 0], Vec::new(), true),
                (&[0], Vec::new(), true),
                (&[], vec![-0.0], true),
            ),
            seq(6, 0.2),
        ),
        "empty_features" => triple(
            (
                (&[2, 4], seq(8, 0.5), true),
                (&[0, 4], Vec::new(), true),
                (&[0], Vec::new(), true),
            ),
            Vec::new(),
        ),
        // Rank 9 and 10 inputs exceed the inline rank 8.
        // Small values: the gradient oracle bounds the error by the magnitude of the result.
        "heap_rank" => triple(
            (
                (
                    &[2, 2, 1, 3, 1, 2, 2, 1, 3],
                    seq(shape_numel(&[2, 2, 1, 3, 1, 2, 2, 1, 3]), 0.05),
                    true,
                ),
                (&[4, 3], seq(12, -0.1), true),
                (&[4], seq(4, 0.3), true),
            ),
            seq(192, 0.01),
        ),
        "heap_rank_vector_weight" => {
            finite_triple([&[2, 1, 2, 1, 2, 1, 2, 1, 2, 3], &[3], &[]], all)
        }
        "demand_input_weight" => finite_triple([&[2, 3, 4], &[5, 4], &[5]], [true, true, false]),
        "demand_input_bias" => finite_triple([&[2, 3, 4], &[5, 4], &[5]], [true, false, true]),
        "demand_weight_bias" => finite_triple([&[2, 3, 4], &[5, 4], &[5]], [false, true, true]),
        "scalar_bias_only" => finite_triple([&[2, 4], &[3, 4], &[]], [false, false, true]),
        "vector_weight_only" => finite_triple([&[2, 3, 4], &[4], &[]], [false, true, false]),
        "grad_signed_seed" => {
            let mut body = finite_triple([&[2, 3, 4], &[5, 4], &[5]], all)?;
            body.seed = (0..30)
                .map(|index| {
                    if index == 7 {
                        -0.0
                    } else {
                        (index as f32 - 14.5) * 0.03
                    }
                })
                .collect();
            Ok(body)
        }
        "grad_nonfinite_seed" => {
            let mut body = finite_triple([&[2, 3, 4], &[5, 4], &[5]], all)?;
            body.seed = seq(30, 0.2);
            body.seed[..5].copy_from_slice(&[NAN, INF, -INF, -0.0, 0.0]);

            Ok(body)
        }
        other => Err(ValidationError::setup(format!(
            "unknown linear edge {other}"
        ))),
    }
}

/// The two operands of a refusal and the bias, if the scenario has one.
fn refusal(name: &str) -> Result<Fixture, ValidationError> {
    let (input, weight): (&[usize], &[usize]) = match name {
        "feature_mismatch" => (&[2, 3], &[4, 5]),
        "rank_zero_input" => (&[], &[3]),
        "rank_zero_weight" => (&[2, 3], &[]),
        _ => (&[2, 3], &[3]),
    };
    if name != "vector_weight_vector_bias" {
        return fixture2(
            (input, &seq(shape_numel(input), 1.0), false),
            (weight, &seq(shape_numel(weight), 1.0), false),
        );
    }
    // A vector weight has no output feature axis for a vector bias.
    Ok(finite_triple([input, weight, &[1]], [false; 3])?.fixture)
}

pub(in crate::correctness) fn linear_edge_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = LinearValidation::contract();
    let mut cases = Vec::new();
    for &(name, orders) in edge_matrix::LINEAR_EDGES {
        let body = scenario(name)?;
        push_orders(
            &mut cases,
            (contract, ("linear", PATH, name), &[]),
            (&body.fixture, orders, body.seed),
        );
    }

    for &(name, kind) in edge_matrix::LINEAR_ERRORS {
        let mut case = order_case(
            contract,
            ("linear", PATH, name),
            spec(
                &refusal(name)?,
                (Vec::new(), 0, None, true),
                (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
            ),
        );
        case.expected_error_kind = Some(kind);
        cases.push(case);
    }

    Ok(cases)
}
