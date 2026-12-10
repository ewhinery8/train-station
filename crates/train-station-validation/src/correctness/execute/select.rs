//! Routes typed and family-specific cases to their existing executor owners.

use crate::ValidationError;
use crate::correctness::alias::gap_rows;
use crate::correctness::cases::SeedCase;
use crate::correctness::execute::{
    CheckRow, cast_gradient, complex, construction, floor_remainder, half, half_arithmetic,
    half_div_floor, half_equality, half_fmod, half_quotient, half_remainder, int, wide,
};
use crate::correctness::{dtype_f64, dtype_half, dtype_int};
use crate::worker::IsolatedWorker;

/// Routes a case to its dedicated executor. `None` means no dedicated executor claims the case
/// and the generic worker path judges it.
pub(super) fn select_executor(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Option<Result<Vec<CheckRow>, ValidationError>> {
    let (candidate, reference) = workers;

    if crate::correctness::ternary_typed::routes(case) {
        return Some(super::ternary_typed::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if crate::correctness::scalar_rhs::FAMILIES.contains(&case.family.as_str()) {
        return Some(super::scalar_rhs::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if matches!(case.family.as_str(), "conv1d" | "conv2d")
        && crate::correctness::conv::dtype(case) != "f32"
    {
        return Some(crate::correctness::conv_edges::execute_typed(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if crate::correctness::oracle::typed_scan::family(&case.family).is_some() {
        return Some(super::scan::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if crate::correctness::oracle::extrema::family(&case.family).is_some() {
        return Some(super::extrema::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == crate::correctness::cases::copy_public::FAMILY {
        return Some(super::copy_public::execute(
            (candidate, reference.as_mut()),
            case,
        ));
    }
    if cast_gradient::routes(case) {
        return Some(cast_gradient::execute(
            (candidate, reference.as_mut()),
            case,
        ));
    }
    if crate::correctness::cases::allocation::FAMILIES.contains(&case.family.as_str()) {
        return Some(super::allocation::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if crate::correctness::construction::FAMILIES.contains(&case.family.as_str())
        || (case.contract.semantic_version() == "typed-1.0.0"
            && matches!(case.family.as_str(), "ones" | "full" | "fill"))
    {
        return Some(construction::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if !case.gap
        && let Some(row) = dtype_half::mask_reduce_row(&case.scenario)
    {
        return Some(half_equality::execute_against(
            (candidate, reference.as_mut()),
            (case, row.expected()),
            oracle,
        ));
    }
    if let Some(row) = dtype_half::logical_row(&case.scenario) {
        return Some(half_equality::execute_against(
            (candidate, reference.as_mut()),
            (case, row.expected()),
            oracle,
        ));
    }
    if let Some(row) = dtype_half::wide_predicate_row(&case.scenario) {
        return Some(half_equality::execute_against(
            (candidate, reference.as_mut()),
            (case, row.expected()),
            oracle,
        ));
    }
    if case.scenario.starts_with("complex_") {
        if case.gap {
            return Some(Ok(gap_rows(case)));
        }
        return Some(complex::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "div_floor" && case.scenario.starts_with("half_div_floor_") {
        if case.gap {
            return Some(Ok(gap_rows(case)));
        }
        return Some(half_div_floor::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "remainder" && case.scenario.starts_with("half_remainder_") {
        if case.gap {
            return Some(Ok(gap_rows(case)));
        }
        return Some(half_remainder::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if matches!(case.family.as_str(), "remainder" | "div_floor") {
        if case.gap {
            return Some(Ok(gap_rows(case)));
        }
        return Some(floor_remainder::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "fmod" && dtype_half::is_float_fmod_gradient(&case.scenario) {
        return Some(half_fmod::execute_float_gradient(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "div_trunc" && case.derivative_order == 1 {
        return Some(half_quotient::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.scenario.starts_with("half_")
        && let Some(rows) = half_executor((&mut *candidate, &mut *reference), case, oracle)
    {
        return Some(rows);
    }
    if dtype_f64::is_f64_family(&case.family) {
        return Some(wide::run_wide_case((candidate, reference), case, oracle));
    }
    if dtype_int::is_int_family(&case.family) {
        if case.gap && case.force_path.is_some() {
            // A kernel path this host cannot run: the recorded gap is the unobserved dispatch.
            return Some(Ok(gap_rows(case)));
        }
        return Some(int::run_int_case((candidate, reference), case, oracle));
    }
    None
}

/// Routes a `half_` scenario to its executor. `None` is a refused arithmetic pair, an
/// expected-error case that the generic path judges.
fn half_executor(
    workers: (&mut IsolatedWorker, &mut Option<IsolatedWorker>),
    case: &SeedCase,
    oracle: bool,
) -> Option<Result<Vec<CheckRow>, ValidationError>> {
    let (candidate, reference) = workers;
    if case.gap {
        return Some(Ok(gap_rows(case)));
    }
    if matches!(
        case.family.as_str(),
        "eq" | "ne" | "lt" | "le" | "gt" | "ge"
    ) {
        return Some(half_equality::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "div_trunc" {
        return Some(half_quotient::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if case.family == "fmod" {
        return Some(half_fmod::execute(
            (candidate, reference.as_mut()),
            case,
            oracle,
        ));
    }
    if dtype_half::is_arithmetic_case(case) {
        // A refused pair is an expected-error case, judged by the generic path.
        if !case.expected_error {
            return Some(half_arithmetic::execute(
                (candidate, reference.as_mut()),
                case,
                oracle,
            ));
        }
    } else {
        return Some(half::execute(candidate, reference.as_mut(), case, oracle));
    }

    None
}
