//! Scenario matrix of `scatter`, `scatter_add` and `masked_scatter`.
//!
//! One table feeds both the seed cases and the shipping ledger, so a scenario
//! cannot be tested without being required, or required without being tested.
//!
//! A [`Mode::Divergent`] scenario names duplicate destinations with both the
//! target and the source tracked. The forward result is LibTorch's, but the
//! source gradient is deliberately not: `scatter` routes a destination's
//! cotangent only to its *last* logical writer (zero to the overwritten writes),
//! where ATen gathers it to every duplicate. The reference comparison of that
//! slot is waived (the ledger row is a workspace divergence) and the independent
//! gradient oracle, written from the definition, decides it.

use train_station::ErrorKind;

use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::correctness::cases::scatter_typed::typed_scenarios;
use crate::correctness::shipping::{
    DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS, supported_typed,
};

/// What a scenario asserts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    /// Forward values against LibTorch and the oracle.
    Forward,
    /// Forward plus a seeded VJP against LibTorch and the oracle.
    Gradient,
    /// Forward plus a seeded VJP whose source slot is decided by the oracle alone.
    Divergent,
    /// Both workers fail with this operation error kind.
    Error(ErrorKind),
}

/// One scenario of a family and the dtype it runs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scenario {
    pub name: &'static str,
    pub dtype: &'static str,
    pub mode: Mode,
}

const fn f32_row(name: &'static str, mode: Mode) -> Scenario {
    Scenario {
        name,
        dtype: "f32",
        mode,
    }
}

const fn typed(name: &'static str, dtype: &'static str) -> Scenario {
    Scenario {
        name,
        dtype,
        mode: Mode::Forward,
    }
}

const INDEX: Mode = Mode::Error(ErrorKind::Index);
const SHAPE: Mode = Mode::Error(ErrorKind::Shape);
const DTYPE: Mode = Mode::Error(ErrorKind::Dtype);
const GRAD: Mode = Mode::Gradient;
const FORWARD: Mode = Mode::Forward;
const DIVERGENT: Mode = Mode::Divergent;

pub(super) const SCATTER: &[Scenario] = &[
    f32_row("dim0", GRAD),
    f32_row("dim1_negative_axis", GRAD),
    f32_row("duplicates", FORWARD),
    f32_row("duplicates_winner", DIVERGENT),
    f32_row("duplicates_base", GRAD),
    f32_row("negative_zero_seed", GRAD),
    f32_row("nonfinite_values", FORWARD),
    f32_row("nonfinite_seed", GRAD),
    f32_row("transposed_target", GRAD),
    f32_row("transposed_source", GRAD),
    f32_row("transposed_index", GRAD),
    f32_row("offset_source", GRAD),
    f32_row("larger_source", FORWARD),
    f32_row("expanded_source", GRAD),
    f32_row("empty_index", GRAD),
    f32_row("rank_zero", GRAD),
    f32_row("scalar_with_vector_index", FORWARD),
    f32_row("row_parallel", DIVERGENT),
    f32_row("row_parallel_dim0", DIVERGENT),
    f32_row("row_parallel_mixed", DIVERGENT),
    f32_row("row_parallel_strided", DIVERGENT),
    typed("i64_target", "i64"),
    typed("bool_target", "bool"),
    f32_row("index_out_of_bounds", INDEX),
    f32_row("negative_index", INDEX),
    f32_row("tail_out_of_bounds", INDEX),
    f32_row("dim_out_of_range", INDEX),
    f32_row("rank_mismatch", SHAPE),
    f32_row("index_larger_than_target", SHAPE),
    f32_row("index_larger_than_source", SHAPE),
    f32_row("index_dtype", DTYPE),
    f32_row("source_dtype", DTYPE),
];

pub(super) const SCATTER_ADD: &[Scenario] = &[
    f32_row("dim0", GRAD),
    f32_row("dim1_negative_axis", GRAD),
    f32_row("duplicates", GRAD),
    f32_row("order_sensitive", GRAD),
    f32_row("negative_zero_seed", GRAD),
    f32_row("negative_zero_values", FORWARD),
    f32_row("nonfinite_values", FORWARD),
    f32_row("nonfinite_seed", GRAD),
    f32_row("transposed_target", GRAD),
    f32_row("transposed_source", GRAD),
    f32_row("transposed_index", GRAD),
    f32_row("offset_source", GRAD),
    f32_row("larger_source", FORWARD),
    f32_row("expanded_source", GRAD),
    f32_row("empty_index", GRAD),
    f32_row("rank_zero", GRAD),
    f32_row("row_parallel", GRAD),
    f32_row("row_parallel_dim0", GRAD),
    f32_row("row_parallel_mixed", GRAD),
    f32_row("row_parallel_strided", GRAD),
    f32_row("index_out_of_bounds", INDEX),
    f32_row("negative_index", INDEX),
    f32_row("tail_out_of_bounds", INDEX),
    f32_row("dim_out_of_range", INDEX),
    f32_row("rank_mismatch", SHAPE),
    f32_row("index_larger_than_target", SHAPE),
    f32_row("index_larger_than_source", SHAPE),
    f32_row("index_dtype", DTYPE),
    f32_row("source_dtype", DTYPE),
];

pub(super) const MASKED_SCATTER: &[Scenario] = &[
    f32_row("contiguous", GRAD),
    f32_row("all_false", GRAD),
    f32_row("all_true", GRAD),
    f32_row("empty_target", GRAD),
    f32_row("rank_zero", GRAD),
    f32_row("broadcast_mask", GRAD),
    f32_row("broadcast_rank", GRAD),
    f32_row("expanded_mask", GRAD),
    f32_row("longer_source", GRAD),
    f32_row("transposed_target", GRAD),
    f32_row("transposed_mask", GRAD),
    f32_row("transposed_source", GRAD),
    f32_row("offset_source", GRAD),
    f32_row("nonfinite_unselected", GRAD),
    f32_row("nonfinite_selected", FORWARD),
    f32_row("negative_zero_seed", GRAD),
    f32_row("multi_block", GRAD),
    f32_row("sparse", FORWARD),
    f32_row("dense", GRAD),
    f32_row("block_exact", FORWARD),
    f32_row("block_plus_one", FORWARD),
    f32_row("multi_block_mixed", GRAD),
    f32_row("multi_block_strided", GRAD),
    typed("i64_target", "i64"),
    typed("bool_target", "bool"),
    f32_row("source_too_short", SHAPE),
    f32_row("mask_not_bool", DTYPE),
    f32_row("mask_larger_than_target", SHAPE),
    f32_row("source_dtype", DTYPE),
];

/// The scenarios and kernel path name of a family.
pub(super) fn matrix(family: &str) -> (&'static [Scenario], &'static str) {
    match family {
        "scatter" => (SCATTER, "scatter_cpu"),
        "scatter_add" => (SCATTER_ADD, "scatter_add_cpu"),
        _ => (MASKED_SCATTER, "masked_scatter_cpu"),
    }
}

/// The ledger row of one scenario at one derivative order.
pub(super) fn scenario_row(
    family: &str,
    at: (u32, &'static [CheckKind]),
    scenario: &Scenario,
) -> LedgerRow {
    let (order, checks) = at;
    let (_, path) = matrix(family);
    let identity = (family, order, path, scenario.name, scenario.dtype);

    if scenario.mode == Mode::Divergent && order == 1 {
        return LedgerRow::new_typed(
            identity,
            ObligationKind::WorkspaceDivergence,
            (ReferenceNote::Available, checks),
        );
    }

    supported_typed(identity, checks)
}

/// Required ledger rows of the three families.
pub(super) fn push_scatter(rows: &mut Vec<LedgerRow>) {
    for family in ["scatter", "scatter_add"] {
        rows.extend(
            typed_scenarios(family)
                .into_iter()
                .map(|scenario| scenario.row()),
        );
    }

    for family in ["scatter", "scatter_add", "masked_scatter"] {
        let (scenarios, path) = matrix(family);
        for scenario in scenarios {
            match scenario.mode {
                Mode::Forward => rows.push(scenario_row(family, (0, FORWARD_CHECKS), scenario)),
                Mode::Gradient | Mode::Divergent => {
                    rows.push(scenario_row(family, (0, FORWARD_CHECKS), scenario));
                    rows.push(scenario_row(family, (1, VJP_CHECKS), scenario));
                }
                Mode::Error(_) => rows.push(scenario_row(family, (0, ERROR_CHECKS), scenario)),
            }
        }

        rows.push(LedgerRow::new_typed(
            (family, 0, path, "automatic", "f32"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, DISPATCH_CHECKS),
        ));

        // LibTorch has no negative strides: the candidate alone runs a reversed target.
        rows.push(LedgerRow::new_typed(
            (family, 0, path, "negative_stride", "f32"),
            ObligationKind::ReferenceGap,
            (ReferenceNote::NormalizedOracle, &[CheckKind::Alias]),
        ));
    }
}
