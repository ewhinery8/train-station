//! Scenario table: the shape, broadcast, empty and nonfinite classes of the binary
//! arithmetic families and of `softmax` / `log_softmax`.
//!
//! One table feeds both the seed cases (`seed_families/edges.rs`) and the shipping ledger rows,
//! in the mechanism of `compose_matrix.rs`, so a row cannot be required without a case or run
//! without being required. The classes are the ones PyTorch 2.14 defines for these operations:
//! a rank-zero operand against rank N, a size-1 axis against a higher rank, a stride-zero
//! (expanded) operand, a zero-size broadcast, NaN, infinity and signed zero in the cotangent and
//! in the operands, and the nonfinite rows of a softmax lane.

use train_station::ErrorKind;

use super::CheckKind;
use super::LedgerRow;
use crate::correctness::shipping::{ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS, supported};

/// Gradient rows whose F64 oracle does not score a nonfinite result ("slot not scored",
/// inconclusive): the candidate gradient is judged against LibTorch's, bit for NaN location, and
/// by gradient state and worker-count invariance. The rows are not oracle-checked and say so.
pub(super) const VJP_PARITY_CHECKS: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::CanonicalInvariance,
];

/// Which derivative orders a scenario is run at.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Orders {
    Forward,
    Gradient,
    /// A gradient judged against LibTorch only (see [`VJP_PARITY_CHECKS`]).
    GradientParity,
    Both,
    /// Forward against the oracle, and a gradient judged against LibTorch only.
    BothParity,
}

impl Orders {
    #[inline]
    pub(super) const fn forward(self) -> bool {
        !matches!(self, Self::Gradient | Self::GradientParity)
    }

    #[inline]
    pub(super) const fn gradient(self) -> bool {
        !matches!(self, Self::Forward)
    }

    #[inline]
    pub(super) const fn gradient_checks(self) -> &'static [CheckKind] {
        match self {
            Self::GradientParity | Self::BothParity => VJP_PARITY_CHECKS,
            _ => VJP_CHECKS,
        }
    }
}

/// The binary arithmetic families that share these rows.
pub(super) const BINARY_FAMILIES: &[&str] = &["add", "sub", "mul", "div", "maximum", "minimum"];

/// Rows of every binary family.
pub(super) const BINARY_EDGES: &[(&str, Orders)] = &[
    ("rank0_left", Orders::Both),
    ("rank0_right", Orders::Both),
    ("rank0_both", Orders::Both),
    ("prefix_rank", Orders::Both),
    ("size1_both", Orders::Both),
    ("zero_size", Orders::Both),
    ("zero_size_inner", Orders::Both),
    ("expanded_left", Orders::Both),
    ("expanded_right", Orders::Both),
    ("grad_nonfinite_seed", Orders::GradientParity),
    ("grad_nonfinite_values", Orders::Gradient),
];

/// Rows `add`, `sub` and `mul` add: a rank-9 broadcast above the inline rank 8, F32
/// overflow to the signed infinities and a leaf used as both operands (accumulation into one
/// gradient).
pub(super) const ARITHMETIC_EDGES: &[(&str, Orders)] = &[
    ("heap_rank", Orders::Both),
    ("overflow", Orders::Forward),
    ("shared_leaf", Orders::Both),
];

/// Rows `div` adds: the rank-9 broadcast, a leaf used as both operands, quotients
/// that overflow or underflow in F32 and the IEEE classes of zero and infinite operands.
pub(super) const QUOTIENT_EDGES: &[(&str, Orders)] = &[
    ("heap_rank", Orders::Both),
    ("shared_leaf", Orders::Both),
    ("quotient_overflow", Orders::Forward),
    ("quotient_underflow", Orders::Forward),
    ("divisor_classes", Orders::Forward),
];

/// Equal operands (and signed zeros) at the selection of `maximum` and `minimum`.
pub(super) const TIE_EDGE: (&str, Orders) = ("tie", Orders::Both);

/// Rows only `maximum` and `minimum` add: both orders of NaN and
/// infinity ties, a rank-zero operand against an empty one, a heap-rank broadcast and a
/// nonfinite cotangent over ties.
pub(super) const EXTREMUM_EDGES: &[(&str, Orders)] = &[
    ("rank0_zero_size", Orders::Both),
    ("heap_rank", Orders::Both),
    ("nan_both_orders", Orders::Forward),
    ("tie_infinity", Orders::Forward),
    ("grad_tie_nonfinite_seed", Orders::GradientParity),
];

/// Scalar `clamp` rows, each with its own bounds (see `seed_families/clamp.rs`):
/// reversed, equal, NaN, infinite and signed-zero bounds, the strict endpoint derivative, NaN
/// input, rank-zero, empty and heap-rank inputs and a nonfinite cotangent; and the one-sided
/// `clamp_min`/`clamp_max` rows (kept-side gradient, infinite and NaN inputs, NaN, infinite and
/// signed-zero bounds, a bound that is the open side's own infinity).
pub(super) const CLAMP_EDGES: &[(&str, Orders)] = &[
    ("min_only", Orders::Both),
    ("max_only", Orders::Both),
    ("min_only_infinities", Orders::Both),
    ("max_only_infinities", Orders::Both),
    ("min_only_nan_bound", Orders::Both),
    ("max_only_nan_bound", Orders::Both),
    ("min_only_infinite_bound", Orders::Both),
    ("max_only_infinite_bound", Orders::Both),
    ("min_only_open_infinity", Orders::Both),
    ("max_only_open_infinity", Orders::Both),
    ("min_only_signed_zero", Orders::Both),
    ("max_only_signed_zero", Orders::Both),
    ("reversed_bounds", Orders::Both),
    ("equal_bounds", Orders::Both),
    ("nan_min", Orders::Both),
    ("nan_max", Orders::Both),
    ("nan_both_bounds", Orders::Both),
    ("endpoints", Orders::Both),
    ("infinite_bounds", Orders::Both),
    ("one_infinite_bound", Orders::Both),
    ("signed_zero_bounds", Orders::Both),
    ("nan_input", Orders::Both),
    ("rank_zero", Orders::Both),
    ("zero_size", Orders::Both),
    ("heap_rank", Orders::Both),
    ("grad_nonfinite_seed", Orders::GradientParity),
];

/// `linear` rows, each with its own operands (see `seed_families/linear_edges.rs`):
/// NaN and infinities in the input, in the weight and bias, opposite infinities, signed zeros,
/// the empty contraction with a `-0` bias (vector and scalar, at rank 1, 2 and 3, where LibTorch
/// copies a fused bias and adds the others to `+0`), an empty feature axis, heap-rank
/// inputs beside a matrix and a vector weight, every pair of requested demands, a lone scalar
/// bias and a lone vector weight, and signed and nonfinite cotangents. Rows whose gradient is
/// nonfinite by the product with a nonfinite operand are judged against LibTorch, bit for NaN
/// location: the F64 oracle does not score a nonfinite gradient. The default rows keep `matrix`,
/// `matrix_bias`, `scalar_bias`, `vector_weight`, `scalar_out`, `features`, `empty_batch`,
/// `empty_k`, the tile rows, the single demands, `strided_weight`, `strided_input` and `shared`.
pub(super) const LINEAR_EDGES: &[(&str, Orders)] = &[
    ("nonfinite_input", Orders::BothParity),
    ("nonfinite_weight_bias", Orders::Forward),
    ("opposite_infinities", Orders::Forward),
    ("signed_zero", Orders::Forward),
    ("k0_negative_zero_bias", Orders::Both),
    ("k0_negative_zero_scalar_bias", Orders::Both),
    ("k0_rank3_negative_zero_bias", Orders::Both),
    ("k0_rank3_negative_zero_scalar_bias", Orders::Both),
    ("k0_rank1_negative_zero_bias", Orders::Forward),
    ("k0_scalar_bias_vector_weight", Orders::Both),
    ("empty_features", Orders::Both),
    ("heap_rank", Orders::Both),
    ("heap_rank_vector_weight", Orders::Both),
    ("demand_input_weight", Orders::Gradient),
    ("demand_input_bias", Orders::Gradient),
    ("demand_weight_bias", Orders::Gradient),
    ("scalar_bias_only", Orders::Gradient),
    ("vector_weight_only", Orders::Gradient),
    ("grad_signed_seed", Orders::Gradient),
    ("grad_nonfinite_seed", Orders::GradientParity),
];

/// `linear` refusals: the error kind each must report before any kernel runs.
pub(super) const LINEAR_ERRORS: &[(&str, ErrorKind)] = &[
    ("feature_mismatch", ErrorKind::Shape),
    ("rank_zero_input", ErrorKind::Shape),
    ("rank_zero_weight", ErrorKind::Shape),
    ("vector_weight_vector_bias", ErrorKind::Shape),
];

/// `mean` rows, each with its own axes (see `seed_families/mean.rs`): negative,
/// multiple, unordered and all axes with and without `keepdim`, rank-zero input and a true scalar
/// output over an empty domain beside per-element empty domains and an empty output, a heap-rank
/// input, transposed, permuted and expanded views, NaN and infinite inputs,
/// signed zeros, a large offset and signed, nonfinite and empty-domain cotangents.
pub(super) const MEAN_EDGES: &[(&str, Orders)] = &[
    ("negative_axis", Orders::Both),
    ("multi_axis", Orders::Both),
    ("unordered_axes", Orders::Forward),
    ("all_axes", Orders::Both),
    ("all_axes_keepdim", Orders::Both),
    ("multi_axis_keepdim", Orders::Both),
    ("rank_zero", Orders::Both),
    ("rank_zero_axis", Orders::Both),
    ("scalar_empty", Orders::Forward),
    ("empty_domain_keepdim", Orders::Forward),
    ("empty_inner_axis", Orders::Forward),
    ("empty_output_inner", Orders::Forward),
    ("heap_rank", Orders::Both),
    ("singleton_axes", Orders::Both),
    ("expanded", Orders::Both),
    ("transposed", Orders::Both),
    ("permuted", Orders::Both),
    ("nan_input", Orders::Forward),
    ("infinite_input", Orders::Forward),
    ("opposite_infinities", Orders::Forward),
    ("signed_zero", Orders::Forward),
    ("large_offset", Orders::Forward),
    ("grad_signed_seed", Orders::Gradient),
    ("grad_nonfinite_seed", Orders::GradientParity),
    ("grad_empty_domain", Orders::Gradient),
];

/// `mean` refusals: the error kind each must report before any kernel runs.
pub(super) const MEAN_ERRORS: &[(&str, ErrorKind)] = &[
    ("duplicate_axis", ErrorKind::Shape),
    ("wrapped_duplicate_axis", ErrorKind::Shape),
    ("outside_axis", ErrorKind::Index),
    ("negative_outside_axis", ErrorKind::Index),
];

/// `var` rows (shared by `std`), each with its own axes, correction and cotangent (see
/// `seed_families/var.rs`): a singleton and a constant row at corrections 0 and 1, correction two,
/// `n == correction` and `n < correction` in the axis form (divisor zero and negative), the
/// whole-tensor form at and below zero degrees of freedom (an element on the mean is NaN, the others
/// infinite), every axis listed, rank-zero input, the largest reference correction, multi-axis,
/// heap-rank, transposed and expanded inputs, NaN, infinite and signed-zero inputs and signed,
/// nonfinite and empty-domain cotangents. Rows whose gradient is infinite or NaN by `var_backward`
/// (`BothParity`) are judged against LibTorch, bit for NaN location: the F64 oracle does not score
/// a nonfinite gradient. The default stats rows keep `axis`, `keepdim`,
/// `empty_domain`, `zero_output`, `strided`, `strided_seed`, `large` and `large_offset`.
pub(super) const VAR_EDGES: &[(&str, Orders)] = &[
    ("singleton_c0", Orders::Both),
    ("singleton_c1", Orders::BothParity),
    ("constant_c0", Orders::Both),
    ("constant_c1", Orders::Both),
    ("constant_dof_zero", Orders::BothParity),
    ("correction_two", Orders::Both),
    ("dof_zero_axis", Orders::BothParity),
    ("dof_negative_axis", Orders::Both),
    ("dof_zero_whole", Orders::BothParity),
    ("dof_negative_whole", Orders::BothParity),
    ("dof_zero_all_axes_listed", Orders::BothParity),
    ("constant_dof_zero_whole", Orders::BothParity),
    ("rank_zero_c0", Orders::Both),
    ("rank_zero_c1", Orders::BothParity),
    ("reference_maximum_correction", Orders::Both),
    ("multi_axis_keepdim", Orders::Both),
    ("all_axes", Orders::Both),
    ("heap_rank", Orders::Both),
    ("transposed", Orders::Both),
    ("expanded", Orders::Both),
    ("nan_input", Orders::Forward),
    ("infinite_input", Orders::Forward),
    ("signed_zero", Orders::Forward),
    ("grad_signed_seed", Orders::Gradient),
    ("grad_nonfinite_seed", Orders::GradientParity),
    ("grad_empty_domain", Orders::Gradient),
];

/// `var` and `std` refusals: the error kind each must report before any kernel runs.
pub(super) const VAR_ERRORS: &[(&str, ErrorKind)] = &[
    ("duplicate_axis", ErrorKind::Shape),
    ("wrapped_duplicate_axis", ErrorKind::Shape),
    ("outside_axis", ErrorKind::Index),
    ("negative_outside_axis", ErrorKind::Index),
];

pub(super) const SOFTMAX_FAMILIES: &[&str] = &["softmax", "log_softmax"];

/// Rows of both softmax families.
pub(super) const SOFTMAX_EDGES: &[(&str, Orders)] = &[
    ("axis_first", Orders::Both),
    ("axis_middle", Orders::Both),
    ("negative_axis", Orders::Both),
    ("rank_zero", Orders::Both),
    ("single_element_axis", Orders::Both),
    ("empty_lane", Orders::Forward),
    ("strided_axis0", Orders::Both),
    ("lane_nan", Orders::Forward),
    ("lane_positive_inf", Orders::Forward),
    ("lane_all_neg_inf", Orders::Forward),
    ("lane_mixed_neg_inf", Orders::Both),
    ("lane_large_offset", Orders::Forward),
    ("lane_offset_1000", Orders::Both),
    ("grad_all_neg_inf", Orders::GradientParity),
    ("grad_nan_lane", Orders::GradientParity),
    ("grad_nonfinite_seed", Orders::GradientParity),
];

/// Rows `log_softmax` already had under these names (`stats.rs`); `softmax` gets them here.
pub(super) const SOFTMAX_ONLY_EDGES: &[(&str, Orders)] = &[
    ("empty_domain", Orders::Forward),
    ("zero_output", Orders::Forward),
    ("strided", Orders::Forward),
    ("strided_seed", Orders::Gradient),
];

/// The rows of one binary family. `mul` and `div` multiply the other operand into the gradient,
/// so nonfinite operands give a nonfinite gradient that the F64 oracle does not score.
pub(super) fn binary_edges(family: &str) -> impl Iterator<Item = (&'static str, Orders)> {
    let tie = matches!(family, "maximum" | "minimum").then_some(TIE_EDGE);
    let parity = matches!(family, "mul" | "div");
    let own = match family {
        "maximum" | "minimum" => Some(EXTREMUM_EDGES),
        "add" | "sub" | "mul" => Some(ARITHMETIC_EDGES),
        "div" => Some(QUOTIENT_EDGES),
        _ => None,
    };

    BINARY_EDGES
        .iter()
        .copied()
        .map(move |(name, orders)| match name {
            "grad_nonfinite_values" if parity => (name, Orders::GradientParity),
            _ => (name, orders),
        })
        .chain(tie)
        .chain(own.into_iter().flatten().copied())
}

/// The rows of one softmax family.
pub(super) fn softmax_edges(family: &str) -> impl Iterator<Item = (&'static str, Orders)> {
    let own = (family == "softmax").then_some(SOFTMAX_ONLY_EDGES);
    SOFTMAX_EDGES
        .iter()
        .copied()
        .chain(own.into_iter().flatten().copied())
}

/// The rows of any family of this table.
pub(super) fn edges_of(family: &str) -> Vec<(&'static str, Orders)> {
    if family == "clamp" {
        CLAMP_EDGES.to_vec()
    } else if family == "linear" {
        LINEAR_EDGES.to_vec()
    } else if family == "mean" {
        MEAN_EDGES.to_vec()
    } else if matches!(family, "var" | "std") {
        VAR_EDGES.to_vec()
    } else if SOFTMAX_FAMILIES.contains(&family) {
        softmax_edges(family).collect()
    } else {
        binary_edges(family).collect()
    }
}

/// Ledger path of a family in this table.
pub(super) fn path_of(family: &str) -> String {
    format!("{family}_cpu_scalar")
}

/// Shipping ledger rows of the table.
pub(super) fn push_rows(rows: &mut Vec<LedgerRow>) {
    for &family in BINARY_FAMILIES
        .iter()
        .chain(SOFTMAX_FAMILIES)
        .chain(&["clamp"])
    {
        push_family(rows, family, edges_of(family));
    }

    push_family(rows, "linear", edges_of("linear"));
    for &(scenario, _) in LINEAR_ERRORS {
        rows.push(supported(
            ("linear", 0, &path_of("linear"), scenario),
            ERROR_CHECKS,
        ));
    }

    push_family(rows, "mean", edges_of("mean"));
    for &(scenario, _) in MEAN_ERRORS {
        rows.push(supported(
            ("mean", 0, &path_of("mean"), scenario),
            ERROR_CHECKS,
        ));
    }

    for family in ["var", "std"] {
        push_family(rows, family, edges_of(family));
        for &(scenario, _) in VAR_ERRORS {
            rows.push(supported(
                (family, 0, &path_of(family), scenario),
                ERROR_CHECKS,
            ));
        }
    }
}

fn push_family(rows: &mut Vec<LedgerRow>, family: &str, edges: Vec<(&'static str, Orders)>) {
    let path = path_of(family);
    for (scenario, orders) in edges {
        if orders.forward() {
            rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
        }
        if orders.gradient() {
            rows.push(supported(
                (family, 1, &path, scenario),
                orders.gradient_checks(),
            ));
        }
    }
}
