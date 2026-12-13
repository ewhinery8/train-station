//! View, indexing, selection and mutation rows of the shipped F32 CPU ledger.

use super::{CheckKind, LedgerRow};
use crate::correctness::edge_matrix::VJP_PARITY_CHECKS;
use crate::correctness::seed_families::{WHERE_ERRORS, WHERE_SCENARIOS, WhereRows};
use crate::correctness::shipping::{
    DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VIEW_CHECKS, VJP_CHECKS, VJP_FD_CHECKS,
    supported,
};

const COMPOSE_FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const COMPOSE_VJP: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

pub(super) fn push_compose_views(rows: &mut Vec<LedgerRow>) {
    rows.extend(crate::correctness::cases::tracked_views::ledger_rows());
    rows.extend(crate::correctness::cases::set_index_typed::ledger_rows());
    rows.push(supported(
        ("select", 0, "select_view", "negative_index"),
        COMPOSE_FORWARD,
    ));
    rows.push(supported(
        ("select", 1, "select_view", "negative_index"),
        COMPOSE_VJP,
    ));
    rows.push(supported(
        ("unfold", 0, "unfold_view", "width_three"),
        COMPOSE_FORWARD,
    ));
    rows.push(supported(
        ("unfold", 1, "unfold_view", "width_three"),
        COMPOSE_VJP,
    ));

    for scenario in [
        "step_two",
        "ellipsis",
        "newaxis",
        "empty",
        "nonuniform",
        "negative_zero_seed",
        "rank_zero",
        "transposed_base",
        "offset_base",
    ] {
        rows.push(supported(
            ("index", 0, "index_view", scenario),
            COMPOSE_FORWARD,
        ));
        rows.push(supported(("index", 1, "index_view", scenario), COMPOSE_VJP));
    }

    for scenario in [
        "replace",
        "broadcast",
        "leading_one",
        "leading_ones",
        "negative_zero_seed",
        "transposed_base",
    ] {
        rows.push(supported(
            ("set_index", 0, "set_index_cpu", scenario),
            COMPOSE_FORWARD,
        ));
        rows.push(supported(
            ("set_index", 1, "set_index_cpu", scenario),
            COMPOSE_VJP,
        ));
    }
}

pub(super) fn push_where(rows: &mut Vec<LedgerRow>) {
    let path = "where_cond_cpu_scalar";

    for (scenario, kind) in WHERE_SCENARIOS {
        // The contiguous and IEEE fixtures hold an unselected NaN, so their norm is not a step scale.
        let (forward, vjp) = match kind {
            WhereRows::Plain => (Some(FORWARD_CHECKS), VJP_CHECKS),
            WhereRows::FiniteDifference => (Some(FORWARD_CHECKS), VJP_FD_CHECKS),
            WhereRows::Strided => (Some(VIEW_CHECKS), VJP_CHECKS),
            WhereRows::SeedOnly => (None, VJP_PARITY_CHECKS),
        };
        if let Some(checks) = forward {
            rows.push(supported(("where_cond", 0, path, scenario), checks));
        }
        rows.push(supported(("where_cond", 1, path, scenario), vjp));
    }

    for scenario in WHERE_ERRORS {
        rows.push(supported(("where_cond", 0, path, scenario), ERROR_CHECKS));
    }

    rows.push(supported(
        ("where_cond", 0, path, "automatic"),
        DISPATCH_CHECKS,
    ));
}

pub(super) fn push_mutation(rows: &mut Vec<LedgerRow>, names: (&str, &str)) {
    let (family, path) = names;
    rows.push(supported(
        (family, 0, path, "functional_rebind"),
        FORWARD_CHECKS,
    ));
    rows.push(supported(
        (family, 1, path, "functional_rebind"),
        VJP_CHECKS,
    ));
    rows.push(supported((family, 0, path, "alias"), VIEW_CHECKS));
    rows.push(supported((family, 0, path, "automatic"), DISPATCH_CHECKS));

    if family == "copy" {
        for scenario in ["transpose_tile_tail", "transpose_tile_team"] {
            rows.push(supported(
                (family, 0, path, scenario),
                &[
                    CheckKind::ForwardStructure,
                    CheckKind::ForwardValues,
                    CheckKind::AccuracyOracle,
                    CheckKind::CanonicalInvariance,
                ],
            ));
            rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
        }
    }
}
