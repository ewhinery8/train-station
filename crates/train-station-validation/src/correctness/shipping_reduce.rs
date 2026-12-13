//! Reduction and statistics rows of the shipped F32 CPU ledger.

use super::LedgerRow;
use crate::correctness::seed_families::{
    MAPPED_REDUCTION_SCENARIOS, REDUCTION_LANE_SCENARIOS, mask_bool_ledger_rows, scan_ledger_rows,
};
use crate::correctness::shipping::{
    ERROR_CHECKS, FORWARD_CHECKS, VALUES_ONLY, VJP_CHECKS, VJP_FD_CHECKS, supported,
};

pub(super) fn push_reductions(rows: &mut Vec<LedgerRow>) {
    rows.extend(super::cases::dtype_arg::ledger_rows());
    rows.extend(super::dtype_half::scan::ledger_rows());
    rows.extend(super::seed_families::extrema_typed_ledger_rows());

    for family in ["softmax", "log_softmax", "logsumexp"] {
        let path = format!("{family}_cpu_scalar");
        for scenario in super::seed_families::SOFTMAX_ROW_SCENARIOS {
            rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
            if scenario.starts_with("n10_") {
                rows.push(supported((family, 1, &path, scenario), VJP_CHECKS));
            }
        }
    }

    for (family, path) in [
        ("sum_dims", "sum_dims_cpu_scalar"),
        ("product", "product_cpu_scalar"),
        ("mean", "mean_cpu_scalar"),
        ("min", "min_cpu_scalar"),
        ("max", "max_cpu_scalar"),
    ] {
        let vjp = if family == "min" || family == "max" {
            VJP_CHECKS
        } else {
            VJP_FD_CHECKS
        };

        rows.push(supported((family, 0, path, "axis"), FORWARD_CHECKS));
        rows.push(supported((family, 1, path, "axis"), vjp));
        rows.push(supported((family, 0, path, "keepdim"), FORWARD_CHECKS));

        if family == "min" || family == "max" {
            rows.push(supported((family, 0, path, "empty_domain"), ERROR_CHECKS));
            for scenario in ["ties_seed", "all_nan_seed"] {
                rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
            }
        } else if family == "mean" {
            rows.push(supported((family, 0, path, "empty_domain"), VALUES_ONLY));
        } else {
            rows.push(supported((family, 0, path, "empty_domain"), FORWARD_CHECKS));
        }

        rows.push(supported((family, 0, path, "zero_output"), VALUES_ONLY));
        rows.push(supported((family, 0, path, "strided"), FORWARD_CHECKS));
        rows.push(supported((family, 0, path, "large"), FORWARD_CHECKS));

        for scenario in ["n10_heap_rank", "n10_large_empty"] {
            rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
            rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
        }

        if family == "product" {
            rows.push(supported((family, 1, path, "one_zero"), VJP_CHECKS));
            rows.push(supported((family, 1, path, "many_zeros"), VJP_CHECKS));
        }
    }

    for (family, path) in [
        ("argmin", "argmin_cpu_scalar"),
        ("argmax", "argmax_cpu_scalar"),
    ] {
        for scenario in [
            "axis",
            "keepdim",
            "strided",
            "large",
            "tie",
            "nan",
            "signed_zero",
        ] {
            rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
        }

        rows.push(supported((family, 0, path, "empty_domain"), ERROR_CHECKS));
        rows.push(supported((family, 0, path, "zero_output"), VALUES_ONLY));
    }

    for (family, path) in [("any", "any_cpu_scalar"), ("all", "all_cpu_scalar")] {
        for scenario in [
            "truth",
            "keepdim",
            "empty_identity",
            "strided",
            "large",
            "scalar",
            "keepdim_all",
            "bool_row",
        ] {
            rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
        }

        rows.push(supported((family, 0, path, "zero_output"), VALUES_ONLY));
    }

    for (family, path) in [("any", "any_cpu_scalar"), ("all", "all_cpu_scalar")] {
        rows.extend(mask_bool_ledger_rows(family, path));
    }

    for (family, path) in [
        ("min", "min_cpu_scalar"),
        ("max", "max_cpu_scalar"),
        ("argmin", "argmin_cpu_scalar"),
        ("argmax", "argmax_cpu_scalar"),
        ("all", "all_cpu_scalar"),
        ("any", "any_cpu_scalar"),
    ] {
        for scenario in REDUCTION_LANE_SCENARIOS {
            if super::oracle::extrema::lane_zero_divergence(family, scenario, 0) {
                rows.push(LedgerRow::new(
                    (family, 0, path, scenario),
                    super::ObligationKind::WorkspaceDivergence,
                    (super::ReferenceNote::Available, FORWARD_CHECKS),
                ));
            } else {
                rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
            }
        }
    }

    push_stats(rows);
    for family in ["var", "std", "norm", "product"] {
        let path = format!("{family}_cpu_scalar");
        for scenario in MAPPED_REDUCTION_SCENARIOS {
            rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
            if scenario.starts_with("n10_") {
                rows.push(supported((family, 1, &path, scenario), VJP_CHECKS));
            }
        }

        let extra = if family == "product" {
            Some("mapped_overflow")
        } else if family == "norm" {
            Some("mapped_p3")
        } else {
            None
        };

        if let Some(scenario) = extra {
            rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
        }
    }
}

fn push_stats(rows: &mut Vec<LedgerRow>) {
    for (family, path) in [
        ("norm", "norm_cpu_scalar"),
        ("var", "var_cpu_scalar"),
        ("std", "std_cpu_scalar"),
        ("logsumexp", "logsumexp_cpu_scalar"),
        ("log_softmax", "log_softmax_cpu_scalar"),
        ("cumsum", "cumsum_cpu_scalar"),
        ("cumprod", "cumprod_cpu_scalar"),
    ] {
        rows.push(supported((family, 0, path, "axis"), FORWARD_CHECKS));
        rows.push(supported((family, 1, path, "axis"), VJP_FD_CHECKS));
        rows.push(supported((family, 0, path, "keepdim"), FORWARD_CHECKS));

        let empty = if family == "logsumexp" {
            VALUES_ONLY
        } else {
            FORWARD_CHECKS
        };
        rows.push(supported((family, 0, path, "empty_domain"), empty));
        rows.push(supported((family, 0, path, "zero_output"), VALUES_ONLY));
        rows.push(supported((family, 0, path, "strided"), FORWARD_CHECKS));
        rows.push(supported((family, 0, path, "large"), FORWARD_CHECKS));
        rows.push(supported((family, 1, path, "strided_seed"), VJP_CHECKS));

        match family {
            "norm" => push_norm(rows, path),
            "logsumexp" => push_masked_lanes(rows, (family, path), LOGSUMEXP_FORWARD),
            "log_softmax" => {
                push_masked_lanes(rows, (family, path), LOG_SOFTMAX_FORWARD);
                rows.push(supported((family, 1, path, "large_offset"), VJP_CHECKS));
            }
            "var" => rows.push(supported((family, 0, path, "large_offset"), FORWARD_CHECKS)),
            _ => {}
        }

        if family == "cumprod" {
            rows.push(supported((family, 1, path, "one_zero"), VJP_CHECKS));
            rows.push(supported((family, 1, path, "many_zeros"), VJP_CHECKS));
        }
        if matches!(family, "cumsum" | "cumprod") {
            rows.extend(scan_ledger_rows(family, path));
        }
    }
}

const LOGSUMEXP_FORWARD: &[&str] = &[
    "positive_inf",
    "all_neg_inf",
    "nan_row",
    "large_offset",
    "large_negative",
];
const LOG_SOFTMAX_FORWARD: &[&str] = &["large_negative"];

/// Nonfinite and large-offset rows plus the masked row whose `-Inf` block
/// sits beside finite blocks.
fn push_masked_lanes(rows: &mut Vec<LedgerRow>, names: (&str, &str), forward: &[&str]) {
    let (family, path) = names;

    for scenario in forward.iter().chain(&["masked_blocks"]) {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported(
        (family, 1, path, "masked_blocks_vjp"),
        VJP_CHECKS,
    ));
}

/// Orders, NaN permutations, boundary subgradients and the nonfinite-norm VJPs
/// compared lane by lane with LibTorch `norm_backward`.
fn push_norm(rows: &mut Vec<LedgerRow>, path: &str) {
    let family = "norm";
    for scenario in [
        "p0",
        "pinf",
        "pninf",
        "p3",
        "nan_first",
        "nan_last",
        "overflow_p2",
    ] {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }

    for scenario in ["empty_negative", "empty_positive_inf"] {
        rows.push(supported((family, 0, path, scenario), ERROR_CHECKS));
    }

    for scenario in [
        "zero_vector",
        "negative_zero",
        "p1_zero",
        "fractional",
        "inf_tie",
        "ninf_tie",
        "inf_lane_pinf",
        "inf_lane_p2",
        "inf_lane_p3",
        "nan_lane_pinf",
        "nan_lane_p1",
        "zero_vector_seed_inf",
        "overflow_p2_vjp",
    ] {
        rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
    }
}
