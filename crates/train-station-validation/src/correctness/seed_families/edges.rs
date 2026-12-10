//! Seed cases: the table of `edge_matrix.rs` built into fixtures.
use super::spec;
use crate::contract::DivValidation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::edge_matrix::{self, Orders};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::seed_graphs::{
    column_slice_unary, diamond_pair, packed, packed_one, packed_pair, shifted_quotient_pair,
};
use crate::correctness::{FORWARD_VALUES, VJP_VALUES};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

/// Operand values that are distinct, nonzero and unlikely to tie: valid for every family.
fn left_values(count: usize) -> Vec<f32> {
    (0..count).map(|index| index as f32 * 0.7 - 1.9).collect()
}

fn right_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (index % 5) as f32 * 0.5 - 1.17)
        .collect()
}

fn seed_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (index % 7) as f32 * 0.25 - 0.6)
        .collect()
}

/// Forward and gradient cases of one scenario over one fixture.
pub(super) fn push_orders(
    cases: &mut Vec<SeedCase>,
    (contract, names, attributes): (OperationContract, (&str, &str, &str), &[u8]),
    (fixture, orders, seed): (&Fixture, Orders, Vec<f32>),
) {
    if orders.forward() {
        cases.push(order_case(
            contract,
            names,
            spec(
                fixture,
                (attributes.to_vec(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }
    if orders.gradient() {
        cases.push(order_case(
            contract,
            names,
            spec(
                fixture,
                (attributes.to_vec(), 1, Some(seed), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }
}

/// The stored values stay at or above 1.13 so that the divisor's gradient `-g l / r^2` is not
/// amplified by more than 1.3 per term: the rows test the stride-zero routing, and a first run
/// at 0.13 (amplification 59) exceeded the oracle's bound at a ratio of 2.26 while the candidate
/// agreed with LibTorch to 2.5e-7.
///
/// A `[rows, cols]` operand with stride zero on the rows, expanded from a stored `[1, cols]` leaf,
/// beside a dense `[rows, cols]` leaf.
fn expanded_pair(
    (rows, cols): (usize, usize),
    expanded_left: bool,
) -> Result<Fixture, ValidationError> {
    let stored_values: Vec<f32> = (0..cols).map(|index| index as f32 * 0.7 + 1.13).collect();

    let (stored, _) = packed(
        "expanded",
        (&[1, cols], &stored_values),
        (true, ViewRecipe::Identity),
    )?;

    let (dense_base, dense) = packed(
        "dense",
        (&[rows, cols], &right_values(rows * cols)),
        (true, ViewRecipe::Identity),
    )?;

    let view = FixtureTensor::new(
        "expanded",
        TensorLayout {
            shape: vec![rows, cols],
            byte_strides: vec![0, 4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "expanded".to_string(),
            leaf_id: Some("leaf-expanded".to_string()),
            view_recipe: ViewRecipe::Expand {
                shape: vec![rows, cols],
            },
        },
    );

    Ok(if expanded_left {
        Fixture::new(vec![stored, dense_base], vec![view, dense])
    } else {
        Fixture::new(vec![dense_base, stored], vec![dense, view])
    })
}

/// The fixture and cotangent length of one binary scenario.
fn binary_fixture(family: &str, scenario: &str) -> Result<(Fixture, Vec<f32>), ValidationError> {
    let inf = f32::INFINITY;

    let dense = |left: &[usize], right: &[usize], out: usize| {
        let fixture = packed_pair(
            (left, &left_values(shape_numel(left))),
            (right, &right_values(shape_numel(right))),
        )?;
        Ok::<_, ValidationError>((fixture, seed_values(out)))
    };

    match scenario {
        "rank0_left" => dense(&[], &[2, 3], 6),
        "rank0_right" => dense(&[2, 3], &[], 6),
        "rank0_both" => dense(&[], &[], 1),
        "prefix_rank" => dense(&[4, 1, 3], &[3], 12),
        "size1_both" => dense(&[4, 1, 3], &[2, 1], 24),
        "zero_size" => dense(&[0, 3], &[1, 3], 0),
        "zero_size_inner" => dense(&[2, 0], &[2, 1], 0),
        "expanded_left" => Ok((expanded_pair((4, 3), true)?, seed_values(12))),
        "expanded_right" => Ok((expanded_pair((4, 3), false)?, seed_values(12))),
        "grad_nonfinite_seed" => Ok((
            packed_pair(
                (&[4], &[1.5, -2.0, 0.5, 3.0]),
                (&[4], &[0.5, 1.25, -1.5, 2.0]),
            )?,
            vec![f32::NAN, inf, -inf, -0.0],
        )),
        // The right operand is never zero: a zero divisor is the dedicated error scenario.
        "grad_nonfinite_values" => Ok((
            packed_pair(
                (&[6], &[f32::NAN, inf, -inf, 0.0, -0.0, 1.0]),
                (&[6], &[1.0, f32::NAN, 2.0, inf, -inf, -3.0]),
            )?,
            vec![1.0, -2.0, 0.5, 1.0, -1.0, 2.0],
        )),
        "rank0_zero_size" => dense(&[], &[0, 2], 0),
        // Rank 9 > the inline rank 8, broadcasting on both sides: 2^9 outputs.
        "heap_rank" => dense(
            &[2, 1, 2, 1, 2, 1, 2, 1, 2],
            &[1, 2, 1, 2, 1, 2, 1, 2, 1],
            512,
        ),
        // F32 overflow of each operation to a signed infinity beside finite and cancelling lanes.
        "overflow" => Ok((
            packed_pair(
                (
                    &[6],
                    &[f32::MAX, f32::MAX, -f32::MAX, 3.0e38, 1.0e30, -1.0e30],
                ),
                (
                    &[6],
                    &[f32::MAX, -f32::MAX, f32::MAX, 3.0e38, 1.0e30, 1.0e30],
                ),
            )?,
            vec![1.0; 6],
        )),
        // F32 quotients beyond the finite range: every overflow is a signed infinity, a divisor
        // below the normal range included, beside finite lanes.
        "quotient_overflow" => Ok((
            packed_pair(
                (
                    &[8],
                    &[
                        f32::MAX,
                        -f32::MAX,
                        1.0e30,
                        -1.0e30,
                        3.0e38,
                        f32::MAX,
                        1.0,
                        6.0,
                    ],
                ),
                (
                    &[8],
                    &[0.5, 0.5, 1.0e-30, 1.0e-30, 1.0e-10, -0.25, 1.0e-45, 3.0],
                ),
            )?,
            vec![1.0; 8],
        )),
        // F32 quotients below the normal range: subnormal results, and underflow to a signed zero.
        "quotient_underflow" => Ok((
            packed_pair(
                (
                    &[8],
                    &[
                        f32::MIN_POSITIVE,
                        -f32::MIN_POSITIVE,
                        1.0e-30,
                        1.0e-45,
                        1.0,
                        -1.0,
                        1.0e-40,
                        -1.0e-45,
                    ],
                ),
                (
                    &[8],
                    &[2.0, 2.0, 1.0e30, 2.0, f32::MAX, f32::MAX, -3.0, 4.0],
                ),
            )?,
            vec![1.0; 8],
        )),
        // Zero and infinite operands on both sides: `x / 0`, `0 / 0`, `inf / inf`, `x / inf`, with
        // each sign of the zero and of the infinity. None is an error.
        "divisor_classes" => Ok((
            packed_pair(
                (
                    &[14],
                    &[
                        inf,
                        -inf,
                        inf,
                        1.0,
                        -1.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        1.0,
                        -1.0,
                        inf,
                        f32::NAN,
                        2.0,
                    ],
                ),
                (
                    &[14],
                    &[
                        inf,
                        inf,
                        -inf,
                        inf,
                        inf,
                        -inf,
                        inf,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        0.0,
                        0.0,
                        f32::NAN,
                    ],
                ),
            )?,
            vec![1.0; 14],
        )),
        // One leaf as both operands (`div`: two overlapping slices of it): the gradient accumulates
        // both slots.
        "shared_leaf" if family == "div" => Ok((
            shifted_quotient_pair(&[1.5, -2.0, 0.5, 3.0, -0.25, 1.25])?,
            seed_values(5),
        )),
        "shared_leaf" => Ok((diamond_pair(&[1.5, -2.0, 0.5, 3.0, -0.25])?, seed_values(5))),
        // NaN in either operand, alone and together, beside finite and infinite values.
        "nan_both_orders" => Ok((
            packed_pair(
                (&[6], &[f32::NAN, 1.0, f32::NAN, inf, f32::NAN, -0.0]),
                (&[6], &[1.0, f32::NAN, f32::NAN, f32::NAN, -inf, f32::NAN]),
            )?,
            vec![1.0; 6],
        )),
        "tie_infinity" => Ok((
            packed_pair(
                (&[5], &[inf, -inf, inf, -inf, 1.0]),
                (&[5], &[inf, -inf, 1.0, 1.0, inf]),
            )?,
            vec![1.0; 5],
        )),
        // Ties split any seed, so a nonfinite or signed-zero seed stays nonfinite or signed.
        "grad_tie_nonfinite_seed" => Ok((
            packed_pair(
                (&[5], &[1.0, 2.0, -0.0, 3.0, 0.0]),
                (&[5], &[1.0, 2.0, 0.0, 3.0, -0.0]),
            )?,
            vec![f32::NAN, inf, -inf, -0.0, 0.0],
        )),
        "tie" => {
            debug_assert!(matches!(family, "maximum" | "minimum"));
            Ok((
                packed_pair(
                    (&[5], &[1.0, 2.0, -0.0, 0.0, 5.0]),
                    (&[5], &[1.0, 2.0, 0.0, -0.0, 4.0]),
                )?,
                vec![1.0, -1.0, 0.5, 2.0, 3.0],
            ))
        }
        other => Err(ValidationError::setup(format!(
            "unknown binary edge {other}"
        ))),
    }
}

/// Edge cases of the binary arithmetic families (`add`, `sub`, `mul`, `div`, `maximum`, `minimum`).
fn binary_edge_cases(
    contract: OperationContract,
    family: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let path = edge_matrix::path_of(family);
    let mut cases = Vec::new();
    for (scenario, orders) in edge_matrix::binary_edges(family) {
        let (fixture, seed) = binary_fixture(family, scenario)?;
        push_orders(
            &mut cases,
            (contract, (family, &path, scenario), &[]),
            (&fixture, orders, seed),
        );
    }

    Ok(cases)
}

/// Input, `dim` and cotangent of one softmax scenario.
struct Lane {
    shape: Vec<usize>,
    values: Vec<f32>,
    dim: i64,
}

fn lane(shape: &[usize], values: Vec<f32>, dim: i64) -> Lane {
    Lane {
        shape: shape.to_vec(),
        values,
        dim,
    }
}

fn softmax_input(scenario: &str) -> Lane {
    let inf = f32::INFINITY;

    let ramp = |count: usize| -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 5) % 11) as f32 * 0.5 - 2.5)
            .collect()
    };

    match scenario {
        "axis_first" => lane(&[3, 4], ramp(12), 0),
        "axis_middle" => lane(&[2, 3, 2], ramp(12), 1),
        "negative_axis" => lane(&[2, 3], ramp(6), -2),
        "rank_zero" => lane(&[], vec![0.5], 0),
        "single_element_axis" => lane(&[3, 1], vec![0.5, -1.0, 2.0], 1),
        "empty_lane" => lane(&[2, 0], Vec::new(), 1),
        "empty_domain" => lane(&[0, 3], Vec::new(), 0),
        "zero_output" => lane(&[2, 0], Vec::new(), 0),
        "lane_nan" => lane(&[3], vec![f32::NAN, 1.0, 2.0], 0),
        "lane_positive_inf" => lane(&[3], vec![1.0, inf, 2.0], 0),
        "lane_all_neg_inf" | "grad_all_neg_inf" => lane(&[3], vec![-inf; 3], 0),
        "lane_mixed_neg_inf" => lane(&[3], vec![-inf, 1.0, -inf], 0),
        "lane_large_offset" => lane(&[3], vec![1.0e8, 1.0e8, 1.0e8], 0),
        // Large enough that a naive `exp` overflows in F32 and F64, small enough for the
        // oracle's finite-difference step (scaled by `1 + |x|`) to stay inside the lane's scale.
        "lane_offset_1000" => lane(&[3], vec![1000.0, 1001.0, 1000.5], 0),
        "grad_nan_lane" => lane(&[3], vec![f32::NAN, 1.0, 2.0], 0),
        "grad_nonfinite_seed" => lane(&[3], vec![0.5, -1.0, 2.0], 0),
        _ => lane(&[3], Vec::new(), 0),
    }
}

fn softmax_seed(scenario: &str, count: usize) -> Vec<f32> {
    match scenario {
        "grad_nonfinite_seed" => vec![f32::NAN, 1.0, f32::NEG_INFINITY],
        _ => (0..count)
            .map(|index| (index % 7) as f32 * 0.5 - 1.5)
            .collect(),
    }
}

/// Edge cases of `softmax` and `log_softmax`.
fn softmax_edge_cases(
    contract: OperationContract,
    family: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let path = edge_matrix::path_of(family);
    let mut cases = Vec::new();

    for (scenario, orders) in edge_matrix::softmax_edges(family) {
        let (fixture, attributes, count) = match scenario {
            "strided_axis0" | "strided" | "strided_seed" => (
                column_slice_unary("input")?,
                if scenario == "strided_axis0" {
                    0i64
                } else {
                    -1
                },
                24,
            ),
            _ => {
                let input = softmax_input(scenario);
                let count = shape_numel(&input.shape);
                (
                    packed_one("input", &input.shape, &input.values)?,
                    input.dim,
                    count,
                )
            }
        };

        push_orders(
            &mut cases,
            (
                contract,
                (family, &path, scenario),
                &attributes.to_le_bytes(),
            ),
            (&fixture, orders, softmax_seed(scenario, count)),
        );
    }

    Ok(cases)
}

/// The edge cases of `operation`: none unless the table names it.
pub(in crate::correctness) fn edge_cases(
    operation: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    use crate::contract::{
        AddValidation, LogSoftmaxValidation, MaximumValidation, MinimumValidation, MulValidation,
        SoftmaxValidation, SubValidation,
    };
    Ok(match operation {
        "add" => binary_edge_cases(AddValidation::contract(), operation)?,
        "sub" => binary_edge_cases(SubValidation::contract(), operation)?,
        "mul" => binary_edge_cases(MulValidation::contract(), operation)?,
        "div" => binary_edge_cases(DivValidation::contract(), operation)?,
        "maximum" => binary_edge_cases(MaximumValidation::contract(), operation)?,
        "minimum" => binary_edge_cases(MinimumValidation::contract(), operation)?,
        "softmax" => softmax_edge_cases(SoftmaxValidation::contract(), operation)?,
        "log_softmax" => softmax_edge_cases(LogSoftmaxValidation::contract(), operation)?,
        "clamp" => super::clamp::clamp_edge_cases()?,
        "linear" => super::linear_edges::linear_edge_cases()?,
        "mean" => super::mean::mean_edge_cases()?,
        "var" | "std" => super::var::moment_edge_cases(operation)?,
        _ => Vec::new(),
    })
}

#[cfg(test)]
mod tests;
