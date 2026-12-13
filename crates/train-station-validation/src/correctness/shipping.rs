//! Current F32 CPU shipping matrix plus explicit future and reference gaps.

use super::{CheckKind, Ledger, LedgerRow, ObligationKind, ReferenceNote};

pub(super) const FORWARD_CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
pub(super) const VIEW_CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::Alias,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
pub(super) const ERROR_CHECKS: &[CheckKind] = &[CheckKind::ExpectedError];
pub(super) const VJP_CHECKS: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
pub(super) const VJP_FD_CHECKS: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::FiniteDifference,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
pub(super) const DISPATCH_CHECKS: &[CheckKind] = &[CheckKind::Dispatch];
const NEGATIVE_STRIDE_CHECKS: &[CheckKind] = &[CheckKind::Alias];

/// Required shipping obligations plus recorded future/reference gaps.
pub fn shipping_ledger() -> Ledger {
    #[cfg(test)]
    {
        // Unit tests share fixed catalogue inputs. Clone the immutable fixture so
        // callers retain independent ownership without rebuilding every scenario.
        static LEDGER: std::sync::OnceLock<Ledger> = std::sync::OnceLock::new();
        LEDGER.get_or_init(build_shipping_ledger).clone()
    }
    #[cfg(not(test))]
    build_shipping_ledger()
}

fn build_shipping_ledger() -> Ledger {
    let mut rows = Vec::new();

    for family in [
        "add",
        "mul",
        "sub",
        "div",
        "pow",
        "atan2",
        "logaddexp",
        "maximum",
        "minimum",
    ] {
        push_binary(&mut rows, family);
    }

    push_domain_values(&mut rows, ("div", "div_cpu_scalar", "zero_divisor"));
    push_zero_divisor_gradient(&mut rows, ("div", "div_cpu_scalar"));
    rows.push(supported(
        ("div", 0, "div_cpu_scalar", "divisor_magnitude"),
        FORWARD_CHECKS,
    ));
    rows.push(supported(
        ("div", 1, "div_cpu_scalar", "divisor_magnitude"),
        VJP_CHECKS,
    ));
    rows.push(supported(
        ("pow", 0, "pow_cpu_scalar", "zero_base_negative_seed"),
        FORWARD_CHECKS,
    ));
    rows.push(supported(
        ("pow", 1, "pow_cpu_scalar", "zero_base_negative_seed"),
        VJP_CHECKS,
    ));
    rows.extend(super::seed_families::pow_mixed::ledger_rows());
    push_fmod(&mut rows);
    push_unary(
        &mut rows,
        ("pow_scalar", "same_shape", "pow_scalar_cpu_scalar"),
    );

    for family in [
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "abs",
        "neg",
        "sign",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
        "relu",
        "sigmoid",
        "silu",
        "leaky_relu",
        "gelu",
        "clamp",
    ] {
        let path = format!("{family}_cpu_scalar");
        push_unary(&mut rows, (family, "same_shape", &path));
    }

    // Outside the mathematical domain the result is the IEEE one,
    // judged by the F64 oracle and LibTorch; the gradient there is judged by LibTorch alone.
    for (family, base) in [
        ("log", "nonpositive"),
        ("log2", "nonpositive"),
        ("log10", "nonpositive"),
        ("log1p", "at_or_below_minus_one"),
        ("sqrt", "negative"),
        ("rsqrt", "nonpositive"),
        ("reciprocal", "zero"),
        ("asin", "outside_unit"),
        ("acos", "outside_unit"),
        ("acosh", "below_one"),
        ("atanh", "unit_pole"),
    ] {
        let path = format!("{family}_cpu_scalar");
        push_domain_values(&mut rows, (family, &path, base));
        for scenario in ["domain_gradient", "domain_gradient_nonfinite_seed"] {
            rows.push(supported(
                (family, 1, &path, scenario),
                super::edge_matrix::VJP_PARITY_CHECKS,
            ));
        }
    }

    push_unary(&mut rows, ("square", "same_shape", "square_cpu_scalar"));
    push_unary(&mut rows, ("softmax", "same_shape", "softmax_cpu_scalar"));
    super::edge_matrix::push_rows(&mut rows);
    super::shipping_compose::push_where(&mut rows);
    push_unary(&mut rows, ("sum", "full_reduce", "sum_cpu_scalar"));
    super::shipping_reduce::push_reductions(&mut rows);
    super::shipping_linalg::push_matmul(&mut rows);
    super::shipping_linalg::push_bmm(&mut rows);
    super::shipping_linalg::push_linear(&mut rows);
    super::shipping_compose::push_mutation(&mut rows, ("copy", "copy_f32_cpu"));
    super::shipping_compose::push_mutation(&mut rows, ("fill", "fill_cpu_scalar"));

    for family in ["eq", "ne", "lt", "le", "gt", "ge"] {
        push_compare(&mut rows, family);
    }
    for family in ["logical_and", "logical_or"] {
        push_logical_binary(&mut rows, family);
    }
    push_logical_not(&mut rows);
    for family in ["isfinite", "isnan", "isinf"] {
        push_classify(&mut rows, family);
    }

    super::shipping_compose::push_compose_views(&mut rows);
    super::compose_matrix::push_join_rows(&mut rows);
    rows.extend(super::cases::join_typed::ledger_rows());
    rows.extend(super::cases::selection_typed::ledger_rows());
    rows.extend(super::cases::where_typed::ledger_rows());
    super::gather_mask_matrix::push_gather_mask(&mut rows);
    super::scatter_matrix::push_scatter(&mut rows);
    rows.extend(super::construction::ledger_rows());
    rows.extend(super::arange_typed::ledger_rows());
    rows.extend(super::linspace_typed::ledger_rows());
    rows.extend(super::linspace_typed::extended::ledger_rows());
    rows.extend(super::uniform_typed::ledger_rows());
    rows.extend(super::normal_typed::ledger_rows());
    rows.extend(super::complex_sampler::ledger_rows());

    for family in ["uniform", "normal", "linspace"] {
        rows.extend(super::uniform_typed::real::ledger_rows(family));
    }
    rows.extend(super::randint_typed::ledger_rows());
    rows.extend(super::randperm_typed::ledger_rows());
    rows.extend(super::conv::ledger_rows());
    rows.extend(super::fused_training::ledger_rows());
    rows.extend(super::conv_edges::complex_rms_ledger_rows());
    rows.extend(super::dtype_f64::ledger_rows());
    rows.extend(super::dtype_half::ledger_rows());
    rows.extend(super::dtype_complex::ledger_rows());
    rows.extend(super::dtype_int::ledger_rows());
    rows.extend(super::dtype_int::half_gap_rows());
    rows.extend(super::dtype_int::complex_gap_rows());
    rows.extend(super::cast_gradient_typed::ledger_rows());
    rows.extend(super::cases::copy_public::ledger_rows());

    super::addcmul_ledger::push_rows(&mut rows);
    super::addcdiv_ledger::push_rows(&mut rows);
    super::lerp_ledger::push_rows(&mut rows);
    rows.extend(super::ternary_typed::additional_ledger_rows());
    rows.extend(super::scalar_rhs::ledger_rows());
    push_gaps(&mut rows);
    super::parity_rows::push(&mut rows);

    Ledger::from_rows(rows)
}

fn push_binary(rows: &mut Vec<LedgerRow>, family: &str) {
    let path = format!("{family}_cpu_scalar");
    rows.push(supported((family, 1, &path, "team4_grad"), VJP_CHECKS));

    if matches!(
        family,
        "add" | "mul" | "sub" | "div" | "logaddexp" | "maximum" | "minimum"
    ) {
        for scenario in ["left_only", "right_only"] {
            rows.push(supported((family, 1, &path, scenario), VJP_CHECKS));
        }
    }

    for scenario in ["contiguous", "broadcast"] {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
        rows.push(supported(
            (family, 1, &path, scenario),
            if scenario == "contiguous" {
                VJP_FD_CHECKS
            } else {
                VJP_CHECKS
            },
        ));
    }

    rows.push(supported((family, 0, &path, "view"), VIEW_CHECKS));
    rows.push(supported((family, 1, &path, "view"), VJP_CHECKS));

    for scenario in ["signed_zero", "nan_inf", "subnormal"] {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    if family == "logaddexp" {
        for prefix in ["cancel", "near_root"] {
            for layout in ["tail", "seed", "broadcast", "stride"] {
                let scenario = format!("{prefix}_{layout}");
                rows.push(supported((family, 0, &path, &scenario), FORWARD_CHECKS));
                if layout != "tail" {
                    rows.push(supported((family, 1, &path, &scenario), VJP_CHECKS));
                }
            }
        }
    }

    if family == "add" {
        rows.push(supported((family, 0, &path, "diamond"), FORWARD_CHECKS));
        rows.push(supported((family, 1, &path, "diamond"), VJP_CHECKS));
        rows.push(supported(
            (family, 0, &path, "detach_alias"),
            FORWARD_CHECKS,
        ));
    }

    rows.push(supported(
        (family, 0, &path, "invalid_broadcast"),
        ERROR_CHECKS,
    ));
    rows.push(supported((family, 0, &path, "automatic"), DISPATCH_CHECKS));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    rows.push(LedgerRow::new(
        (family, 0, &path, "negative_stride"),
        ObligationKind::ReferenceGap,
        (ReferenceNote::NormalizedOracle, NEGATIVE_STRIDE_CHECKS),
    ));
}

fn push_fmod(rows: &mut Vec<LedgerRow>) {
    let family = "fmod";
    let path = "fmod_cpu_scalar";
    rows.push(supported((family, 1, path, "team4_grad"), VJP_CHECKS));

    for scenario in ["contiguous", "broadcast"] {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
        rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
    }

    rows.push(supported((family, 0, path, "view"), VIEW_CHECKS));
    rows.push(supported((family, 1, path, "view"), VJP_CHECKS));

    for scenario in ["signed_zero", "nan_inf", "subnormal"] {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported(
        (family, 0, path, "invalid_broadcast"),
        ERROR_CHECKS,
    ));
    rows.push(supported((family, 0, path, "automatic"), DISPATCH_CHECKS));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }

    rows.push(LedgerRow::new(
        (family, 0, path, "negative_stride"),
        ObligationKind::ReferenceGap,
        (ReferenceNote::NormalizedOracle, NEGATIVE_STRIDE_CHECKS),
    ));

    push_domain_values(rows, (family, path, "zero_divisor"));
    push_zero_divisor_gradient(rows, (family, path));
}

/// IEEE forward rows of an element outside the mathematical domain (or a zero divisor) at the
/// first lane group, in the SIMD tail and in a later worker partition:
/// the F64 oracle and LibTorch judge the same `inf` or NaN.
fn push_domain_values(rows: &mut Vec<LedgerRow>, names: (&str, &str, &str)) {
    let (family, path, base) = names;
    for scenario in [base, "invalid_tail", "invalid_late_partition"] {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }
}

/// The gradient of a division or fmod by zero: LibTorch's `inf` and NaN, judged without the
/// F64 oracle (it does not score a nonfinite gradient).
fn push_zero_divisor_gradient(rows: &mut Vec<LedgerRow>, names: (&str, &str)) {
    let (family, path) = names;
    rows.push(supported(
        (family, 1, path, "zero_divisor_gradient"),
        super::edge_matrix::VJP_PARITY_CHECKS,
    ));
}

fn push_unary(rows: &mut Vec<LedgerRow>, names: (&str, &str, &str)) {
    let (family, scenario, path) = names;

    if family == "sum" {
        for scenario in ["shape_heap_rank", "shape_huge_empty"] {
            rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
            rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
        }
    }

    if family != "sum" {
        rows.push(supported((family, 1, path, "team4_grad"), VJP_CHECKS));
    }

    rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    rows.push(supported((family, 1, path, scenario), VJP_FD_CHECKS));

    if !matches!(family, "sum" | "pow_scalar" | "softmax") {
        rows.push(supported(
            (family, 0, path, "special_values"),
            FORWARD_CHECKS,
        ));
    }

    if !matches!(family, "sum" | "square" | "pow_scalar" | "softmax") {
        rows.push(supported((family, 1, path, "special_values"), VJP_CHECKS));
    }
    rows.push(supported((family, 0, path, "automatic"), DISPATCH_CHECKS));

    for extra in SIMD_SCENARIOS {
        rows.push(supported((family, 0, path, extra), FORWARD_CHECKS));
    }
}

fn push_compare(rows: &mut Vec<LedgerRow>, family: &str) {
    let path = format!("{family}_cpu_scalar");

    for scenario in ["contiguous", "broadcast", "nan"] {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported((family, 0, &path, "view"), VIEW_CHECKS));
    rows.push(supported(
        (family, 0, &path, "invalid_broadcast"),
        ERROR_CHECKS,
    ));
    rows.push(supported((family, 0, &path, "automatic"), DISPATCH_CHECKS));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    if matches!(family, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
        for &scenario in super::seed_predicates::COMPARISON_EDGES {
            rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
        }
    }

    rows.push(LedgerRow::new(
        (family, 0, &path, "negative_stride"),
        ObligationKind::ReferenceGap,
        (ReferenceNote::NormalizedOracle, NEGATIVE_STRIDE_CHECKS),
    ));
}

fn push_logical_binary(rows: &mut Vec<LedgerRow>, family: &str) {
    let path = format!("{family}_cpu_scalar");

    for scenario in ["contiguous", "broadcast"] {
        rows.push(supported_bool((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported_bool(
        (family, 0, &path, "invalid_broadcast"),
        ERROR_CHECKS,
    ));
    rows.push(supported_bool(
        (family, 0, &path, "automatic"),
        DISPATCH_CHECKS,
    ));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported_bool((family, 0, &path, scenario), FORWARD_CHECKS));
    }

    rows.push(LedgerRow::new_typed(
        (family, 0, &path, "negative_stride", "bool"),
        ObligationKind::ReferenceGap,
        (ReferenceNote::NormalizedOracle, NEGATIVE_STRIDE_CHECKS),
    ));
}

fn push_classify(rows: &mut Vec<LedgerRow>, family: &str) {
    let path = format!("{family}_cpu_scalar");

    for scenario in [
        "contiguous",
        "empty",
        "signed_zero",
        "subnormal",
        "nan_inf",
        "tail_nan",
        "bool",
        "i64",
    ] {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }
    rows.push(supported((family, 0, &path, "automatic"), DISPATCH_CHECKS));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported((family, 0, &path, scenario), FORWARD_CHECKS));
    }
}

fn push_logical_not(rows: &mut Vec<LedgerRow>) {
    let path = "logical_not_cpu_scalar";
    rows.push(supported_bool(
        ("logical_not", 0, path, "same_shape"),
        FORWARD_CHECKS,
    ));
    rows.push(supported_bool(
        ("logical_not", 0, path, "automatic"),
        DISPATCH_CHECKS,
    ));

    for scenario in SIMD_SCENARIOS {
        rows.push(supported_bool(
            ("logical_not", 0, path, scenario),
            FORWARD_CHECKS,
        ));
    }
}

const SIMD_SCENARIOS: &[&str] = &[
    "width_0", "width_1", "width_3", "width_4", "width_5", "width_7", "width_8", "width_9",
    "width_15", "width_16", "width_17", "offset",
];

/// A supported-domain row for a dtype other than F32.
pub(super) fn supported_typed(
    identity: (&str, u32, &str, &str, &'static str),
    checks: &'static [CheckKind],
) -> LedgerRow {
    LedgerRow::new_typed(
        identity,
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    )
}

fn supported_bool(identity: (&str, u32, &str, &str), checks: &'static [CheckKind]) -> LedgerRow {
    let (family, order, path, scenario) = identity;
    LedgerRow::new_typed(
        (family, order, path, scenario, "bool"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    )
}

fn push_gaps(rows: &mut Vec<LedgerRow>) {
    rows.push(LedgerRow::new(
        ("add", 0, "add_cuda", "cuda"),
        ObligationKind::FutureGap,
        (ReferenceNote::Unavailable, FORWARD_CHECKS),
    ));

    for case in super::seed_graphs::higher_cases().expect("valid higher-order fixtures") {
        rows.push(LedgerRow::new(
            ("higher_order", 2, "functional", &case.scenario),
            ObligationKind::SupportedDomain,
            (
                ReferenceNote::Available,
                &[CheckKind::HigherOrder, CheckKind::AnalyticIdentity],
            ),
        ));
    }
}

pub(super) fn ledger_bytes<'a>(rows: impl IntoIterator<Item = &'a LedgerRow>) -> String {
    let mut text = String::from(
        "obligation_id family dtype device order path scenario kind reference checks\n",
    );

    for row in rows {
        let checks: Vec<&str> = row.checks().iter().map(|kind| kind.as_str()).collect();
        text.push_str(&format!(
            "{} {} {} {} {} {} {} {} {} {}\n",
            row.id(),
            row.family(),
            row.dtype(),
            row.device(),
            row.derivative_order(),
            row.path(),
            row.scenario(),
            row.kind().as_str(),
            row.reference().as_str(),
            checks.join(","),
        ));
    }

    text
}

pub(super) fn supported(
    identity: (&str, u32, &str, &str),
    checks: &'static [CheckKind],
) -> LedgerRow {
    LedgerRow::new(
        identity,
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    )
}

/// Forward structure and values only (empty-domain and zero-output rows).
pub(super) const VALUES_ONLY: &[CheckKind] =
    &[CheckKind::ForwardStructure, CheckKind::ForwardValues];
