//! Forced-path expansion: one copy of each executable seed case per registered kernel path.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::cases_catalog::{
    RegisteredPath, family_dtype, host_has_feature, registered_complex_kernel_paths,
    registered_float_paths,
};
use crate::correctness::{
    CheckKind, LedgerRow, ObligationKind, ReferenceNote, dtype_complex, dtype_f64, dtype_half,
    dtype_int, training_paths,
};

/// Add one forced-path copy of every executable case per registered kernel path.
pub(super) fn with_forced_paths(
    mut cases: Vec<SeedCase>,
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    if all_dispatch_paths {
        let complex_paths = registered_complex_kernel_paths(operation)?;
        for prototype in forced_prototypes(&cases) {
            // Typed joins have a dedicated seeded executor. Its own invariance sweep
            // forces every eligible ISA and concrete tile/team schedule.
            if prototype.scenario.starts_with("typed_join_") {
                continue;
            }
            let complex = prototype.scenario.starts_with("complex_");
            let actual_paths = forced_paths(operation, &prototype)?;
            let admitted = if complex {
                &complex_paths
            } else {
                &actual_paths
            };

            for path in admitted {
                // Packed pointwise specialists require equal shapes. The fixture's live
                // layouts prove that boundary; other complex scenarios force the portable path.
                if complex
                    && path.feature.is_some()
                    && matches!(
                        prototype.family.as_str(),
                        "add" | "sub" | "mul" | "div" | "square"
                    )
                    && !dtype_complex::packed_pointwise(&prototype)
                {
                    continue;
                }
                if dtype_int::is_int_family(&prototype.family)
                    && (prototype.family == "cast_int" || host_has_feature(path.feature.as_deref()))
                    && !dtype_int::serves(&prototype, path)
                {
                    // The kernel runs here but its lane table does not serve this call.
                    continue;
                }
                if matches!(operation, "conv1d" | "conv2d")
                    && path.feature.is_some()
                    && prototype.scenario != "packed"
                {
                    continue;
                }

                let mut forced = prototype.clone().with_force(&path.name, &path.version);
                if complex && prototype.family == "matmul" {
                    // The baseline sweeps every concrete schedule once; forced copies still
                    // judge their own forward/VJP output and dispatch.
                    forced
                        .checks
                        .retain(|check| *check != CheckKind::CanonicalInvariance);
                }
                if !host_has_feature(path.feature.as_deref()) {
                    unavailable_isa_gap(&mut forced, path, complex);
                }

                cases.push(forced);
            }
        }
    }
    Ok(cases)
}

/// The executable cases that get a forced copy per registered path.
fn forced_prototypes(cases: &[SeedCase]) -> Vec<SeedCase> {
    cases
        .iter()
        .filter(|case| !case.expected_error && !case.gap && case.force_path.is_none())
        .filter(|case| {
            // Typed view and assignment rows judge the one view or copy body on the default
            // path; their dedicated executors reject a forced copy.
            !case
                .scenario
                .starts_with(crate::correctness::seed_families::pow_mixed::PREFIX)
                && !case.scenario.starts_with(super::tracked_views::PREFIX)
                && !case.scenario.starts_with(super::set_index_typed::PREFIX)
        })
        .filter(|case| {
            // Heavy F64 and integer scenarios are forced by the invariance sweep instead.
            !dtype_f64::is_f64_family(&case.family)
                || dtype_f64::forces_each_path(&case.family, &case.scenario)
        })
        .filter(|case| !dtype_int::is_int_family(&case.family) || dtype_int::forces_path(case))
        .filter(|case| {
            !(case.scenario.starts_with("half_equality_")
                || case.scenario.starts_with("half_ne_")
                || case.scenario.starts_with("half_lt_")
                || case.scenario.starts_with("half_le_")
                || case.scenario.starts_with("half_gt_")
                || case.scenario.starts_with("half_ge_"))
                || dtype_half::forces_equality_path(case)
        })
        .filter(|case| {
            // The wide predicates run each dtype's one comparison or classification kernel.
            !case.scenario.starts_with(dtype_half::WIDE_PREDICATE_PREFIX)
                && !case.scenario.starts_with(dtype_half::LOGICAL_PREFIX)
        })
        .filter(|case| {
            !case.scenario.starts_with("half_fmod_") || dtype_half::forces_fmod_path(case)
        })
        .filter(|case| {
            !matches!(case.family.as_str(), "remainder" | "div_floor")
                || dtype_half::forces_remainder_path(case)
        })
        .filter(|case| dtype_half::forces_arithmetic_path(case))
        .filter(|case| !(case.family == "div_trunc" && case.derivative_order == 1))
        .filter(|case| !dtype_half::is_float_fmod_gradient(&case.scenario))
        .cloned()
        .collect()
}

fn n10_scalar_sum_delegates_to_sum(case: &SeedCase) -> bool {
    let dtype = match case.scenario.as_str() {
        "half_f16_n10_reduce_scalar" => "f16",
        "half_bf16_n10_reduce_scalar" => "bf16",
        _ => return false,
    };
    case.family == "sum_dims"
        && case.derivative_order <= 1
        && case.attributes == train_station::ReduceOptions::all().encode()
        && matches!(case.fixture.tensors(), [input] if input.shape().is_empty())
        && matches!(case.fixture.bases(), [base]
            if base.shape().is_empty() && base.dtype() == dtype && base.bytes().len() == 2)
}

/// Record a forced copy of a kernel whose ISA the host lacks as a reference gap.
fn unavailable_isa_gap(forced: &mut SeedCase, path: &RegisteredPath, complex: bool) {
    forced.gap = true;
    if dtype_f64::is_f64_family(&forced.family)
        || dtype_int::is_int_family(&forced.family)
        || complex
    {
        // The recorded gap is the unobserved dispatch, nothing else.
        forced.checks = vec![CheckKind::Dispatch];
    }

    let mut scenario = format!("{}-unavailable_isa", forced.scenario);
    if forced.family == "gelu" && forced.attributes.first().copied() == Some(1) {
        scenario.push_str("-tanh");
    }

    forced.obligation_ids = vec![
        LedgerRow::new_typed(
            (
                &forced.family,
                forced.derivative_order,
                &path.name,
                &scenario,
                if complex {
                    if forced.fixture.bases()[0].dtype() == "c64" {
                        "c64"
                    } else {
                        "c128"
                    }
                } else {
                    rounded_dtype(forced).unwrap_or_else(|| family_dtype(&forced.family))
                },
            ),
            ObligationKind::ReferenceGap,
            (ReferenceNote::Unavailable, &[CheckKind::Dispatch]),
        )
        .id()
        .to_string(),
    ];
}

fn rounded_dtype(case: &SeedCase) -> Option<&'static str> {
    if crate::correctness::fused_training::FAMILIES.contains(&case.family.as_str()) {
        match case.fixture.bases().first().map(|base| base.dtype()) {
            Some("f16") => return Some("f16"),
            Some("bf16") => return Some("bf16"),
            _ => {}
        }
    }
    if let Some(dtype) = dtype_half::mask_reduce_dtype(case) {
        return Some(dtype);
    }
    if case.family == "div_floor_int" {
        return dtype_int::result_dtype(case);
    }
    dtype_half::div_floor_cases::result_dtype(case)
        .or_else(|| dtype_half::floor_half_result_dtype(case))
        .or_else(|| dtype_half::remainder_result_dtype(case))
        .or_else(|| dtype_half::remainder_half_result_dtype(case))
}

/// The kernels a forced copy of `prototype` can select: the actual operation owner's, except the
/// floor `remainder` or `div_floor` of an F64 result, whose kernels the F32 listing excludes.
fn forced_paths(
    operation: &str,
    prototype: &SeedCase,
) -> Result<Vec<RegisteredPath>, ValidationError> {
    if n10_scalar_sum_delegates_to_sum(prototype) {
        // The public all-axis SumDims method dispatches Sum for these scalar
        // fixtures, so force the actual owner while keeping every baseline check.
        return training_paths::paths("sum", &prototype.fixture, &[]);
    }
    if prototype.family == "div_floor_int" {
        return dtype_int::paths_for_case(prototype);
    }
    if rounded_dtype(prototype) == Some("f64") && dtype_half::mask_reduce_dtype(prototype).is_none()
    {
        return Ok(registered_float_paths(operation)?
            .into_iter()
            .filter(|path| path.name.contains("_f64_"))
            .collect());
    }

    training_paths::paths(operation, &prototype.fixture, &prototype.attributes)
}

#[cfg(test)]
mod tests;
