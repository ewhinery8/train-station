//! Scenario matrix of F32 CPU `stack`, `concatenate` and `compact`.
//!
//! One table feeds both the seed cases and the shipping ledger, so a scenario
//! cannot be tested without being required, or required without being tested.
//! The reference for the joins is `torch.stack` and `torch.cat`; `compact` has no
//! LibTorch twin and its recipe is `contiguous`. The forward oracle and the
//! adjoint (a slice, select or identity of the cotangent) are independent
//! scalar loops in `oracle/eval_compose.rs`.
//!
//! Invalid-argument rows (ragged shapes, a rank mismatch, a rank-zero concatenation, an axis
//! out of range) require both workers to fail with the same operation error kind; the native
//! recipes classify them through `require_join`.

use train_station::ErrorKind;

use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::correctness::gather_mask_matrix::{Mode, Scenario, f32_row};
use crate::correctness::shipping::{DISPATCH_CHECKS, ERROR_CHECKS, supported_typed};

const SHAPE: Mode = Mode::Error(ErrorKind::Shape);
const INDEX: Mode = Mode::Error(ErrorKind::Index);

pub(super) const STACK: &[Scenario] = &[
    f32_row("insert", Mode::Gradient),
    f32_row("negative_axis", Mode::Gradient),
    f32_row("middle_axis", Mode::Gradient),
    f32_row("row_bands_tail", Mode::Gradient),
    f32_row("one_piece", Mode::Gradient),
    f32_row("zero_size_pieces", Mode::Gradient),
    f32_row("rank_zero_pieces", Mode::Gradient),
    f32_row("repeated_tensor", Mode::Gradient),
    f32_row("mixed_layouts", Mode::Gradient),
    f32_row("transposed", Mode::Gradient),
    f32_row("transpose_tile_tail", Mode::Gradient),
    f32_row("transpose_tile_team", Mode::Gradient),
    f32_row("expanded", Mode::Gradient),
    f32_row("nonfinite_values", Mode::Forward),
    f32_row("negative_zero_seed", Mode::Gradient),
    f32_row("ragged_shape", SHAPE),
    f32_row("rank_mismatch", SHAPE),
    f32_row("axis_out_of_range", INDEX),
];

pub(super) const CONCATENATE: &[Scenario] = &[
    f32_row("join", Mode::Gradient),
    f32_row("negative_axis", Mode::Gradient),
    f32_row("middle_axis", Mode::Gradient),
    f32_row("one_piece", Mode::Gradient),
    f32_row("zero_size_piece", Mode::Gradient),
    f32_row("empty_output", Mode::Gradient),
    f32_row("repeated_tensor", Mode::Gradient),
    f32_row("mixed_layouts", Mode::Gradient),
    f32_row("transposed", Mode::Gradient),
    f32_row("transpose_tile_tail", Mode::Gradient),
    f32_row("transpose_tile_team", Mode::Gradient),
    f32_row("expanded", Mode::Gradient),
    f32_row("nonfinite_values", Mode::Forward),
    f32_row("negative_zero_seed", Mode::Gradient),
    f32_row("ragged_shape", SHAPE),
    f32_row("rank_mismatch", SHAPE),
    f32_row("rank_zero_join", SHAPE),
    f32_row("axis_out_of_range", INDEX),
];

pub(super) const COMPACT: &[Scenario] = &[
    f32_row("exact_copy", Mode::Gradient),
    f32_row("empty", Mode::Gradient),
    f32_row("transposed", Mode::Gradient),
    f32_row("transpose_tile_tail", Mode::Gradient),
    f32_row("transpose_tile_team", Mode::Gradient),
    f32_row("expanded", Mode::Gradient),
    f32_row("offset", Mode::Gradient),
    f32_row("rank_zero", Mode::Gradient),
    f32_row("nonfinite_values", Mode::Forward),
    f32_row("negative_zero_seed", Mode::Gradient),
];

/// The scenarios and kernel path name of a family.
pub(super) fn matrix(family: &str) -> (&'static [Scenario], &'static str) {
    match family {
        "stack" => (STACK, "stack_cpu"),
        "concatenate" => (CONCATENATE, "concatenate_cpu"),
        _ => (COMPACT, "compact_cpu"),
    }
}

/// Forward checks of a join row: structure, values and the independent oracle.
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
/// Reverse checks of a join row: the VJP, the gradient state and the independent adjoint.
const GRADED: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

/// The ledger checks of one scenario at one derivative order.
pub(super) fn checks(mode: Mode, order: u32) -> &'static [CheckKind] {
    match (mode, order) {
        (Mode::Error(_), _) => ERROR_CHECKS,
        (_, 0) => FORWARD,
        _ => GRADED,
    }
}

/// Required ledger rows of the three families.
pub(super) fn push_join_rows(rows: &mut Vec<LedgerRow>) {
    for family in ["stack", "concatenate", "compact"] {
        let (scenarios, path) = matrix(family);

        for scenario in scenarios {
            let row = |order| {
                supported_typed(
                    (family, order, path, scenario.name, scenario.dtype),
                    checks(scenario.mode, order),
                )
            };
            match scenario.mode {
                Mode::Forward | Mode::Error(_) => rows.push(row(0)),
                Mode::Gradient => {
                    rows.push(row(0));
                    rows.push(row(1));
                }
            }
        }

        rows.push(LedgerRow::new_typed(
            (family, 0, path, "automatic", "f32"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, DISPATCH_CHECKS),
        ));
        // LibTorch has no negative strides: the candidate alone runs a reversed first piece.
        rows.push(LedgerRow::new_typed(
            (family, 0, path, "negative_stride", "f32"),
            ObligationKind::ReferenceGap,
            (ReferenceNote::NormalizedOracle, &[CheckKind::Alias]),
        ));
    }
}
