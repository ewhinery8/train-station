//! Per-family seed matrices for shipped F32 CPU operations.

use super::CheckKind;
use crate::Fixture;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::OrderSpec;

pub(super) fn spec<'a>(
    fixture: &'a Fixture,
    body: (Vec<u8>, u32, Option<Vec<f32>>, bool),
    rest: (&'static [CheckKind], EquivalenceKind),
) -> OrderSpec<'a> {
    let (attributes, derivative_order, seed, expected_error) = body;
    let (checks, equivalence) = rest;
    OrderSpec {
        fixture,
        attributes,
        derivative_order,
        seed,
        expected_error,
        checks,
        equivalence,
    }
}

pub(super) struct PairBody<'a> {
    pub left: (&'a [usize], &'a [f32]),
    pub right: (&'a [usize], &'a [f32]),
    pub seed: Option<Vec<f32>>,
    pub expected_error: bool,
}

mod addcdiv;
mod addcmul;
mod binary;
mod clamp;
mod compose;
mod copy;
mod domain;
mod edges;
mod fixture_parts;
mod gather_mask;
mod gather_mask_masks;
mod gather_mask_support;
mod gather_mask_teams;
mod index;
mod join;
mod lane_fixtures;
mod lerp;
mod linear_edges;
mod logaddexp;
mod mapped_reduce;
mod mask_bool;
mod matrix_assembler;
mod mean;
mod mutation;
pub(in crate::correctness) mod pow_mixed;
mod pow_product;
mod pow_vjp_ranges;
mod projection;
mod projection_linear;
mod reduction;
mod scan_lanes;
mod scatter;
mod scatter_masked;
mod scatter_support;
mod softmax_rows;
mod stats;
mod unary_matmul;
mod var;
mod where_cond;
pub(super) use addcdiv::addcdiv_family;
pub(super) use addcmul::addcmul_family;
pub(super) use binary::{binary_family, div_family, fmod_family, pow_family, pow_scalar_family};
pub(super) use compose::{select_cases, unfold_cases};
pub(super) use domain::zero_divisor_cases;
pub(super) use edges::edge_cases;
pub(super) use gather_mask::{gather_cases, index_select_cases};
pub(super) use gather_mask_masks::{masked_fill_cases, masked_select_cases};
pub(super) use index::{index_cases, set_index_cases};
pub(super) use join::{compact_cases, concatenate_cases, stack_cases};
pub(super) use lane_fixtures::{
    WIDTH_SCENARIOS, live_layout_cases, simd_binary_fixtures, simd_nonzero_binary_fixtures,
    simd_unary_fixtures,
};
pub(super) use lerp::lerp_family;
pub(super) use mapped_reduce::SCENARIOS as MAPPED_REDUCTION_SCENARIOS;
pub(super) use mask_bool::{ledger_rows as mask_bool_ledger_rows, scenarios as mask_bool_cases};
pub(super) use mutation::{
    dispatch_case, forward_case, inner_slice_unary, mutation_family, negative_stride_gap,
    pair_cases, view_add_like,
};
pub(super) use projection::bmm_family;
pub(super) use projection_linear::linear_family;
pub(super) use reduction::{
    REDUCTION_LANE_SCENARIOS, extrema_typed_cases, extrema_typed_ledger_rows, index_family,
    mask_family, reduction_family,
};
pub(super) use scan_lanes::ledger_rows as scan_ledger_rows;
#[cfg(test)]
pub(super) use scan_lanes::{
    SCENARIOS as SCAN_LANE_SCENARIOS, VJP_SCENARIOS as SCAN_VJP_SCENARIOS,
};
pub(super) use scatter::{scatter_add_cases, scatter_cases};
pub(super) use scatter_masked::masked_scatter_cases;
pub(super) use softmax_rows::{SCENARIOS as SOFTMAX_ROW_SCENARIOS, cases as softmax_row_cases};
pub(super) use stats::stats_family;
pub(super) use unary_matmul::outside_domain;
pub(super) use unary_matmul::{gelu_family, matmul_family, tanh_variant, unary_family};
pub(super) use where_cond::{WHERE_ERRORS, WHERE_SCENARIOS, WhereRows, where_family};
