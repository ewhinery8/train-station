//! Resolve a forced integer case's kernel identity to its legal concrete schedule.

use crate::ValidationError;
use crate::correctness::SeedCase;
use crate::correctness::dtype_int;
use crate::worker::CaseRequest;

pub(super) fn forward_request(case: &SeedCase) -> Result<CaseRequest, ValidationError> {
    let request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode()?),
    );

    let Some((kernel, version)) = &case.force_path else {
        return Ok(request);
    };

    let elementwise_candidate = matches!(
        case.family.as_str(),
        "abs_int"
            | "neg_int"
            | "sign_int"
            | "square_int"
            | "relu_int"
            | "clamp_int"
            | "maximum_int"
            | "minimum_int"
    ) && matches!(kernel.rsplit('_').next(), Some("sse" | "avx2"));
    let integer_extrema = matches!(
        case.family.as_str(),
        "min_int"
            | "max_int"
            | "argmin_int"
            | "argmax_int"
            | "min_dim_int"
            | "max_dim_int"
            | "min_all_int"
            | "max_all_int"
    ) && !kernel.ends_with("_cpu_scalar");
    if !elementwise_candidate && !integer_extrema {
        return Ok(request.with_force_path(kernel, version));
    }

    // The case records the kernel identity. Force-only kernels require an actual listed
    // schedule as well; the fixture's layouts determine whether this is packed or strided.
    let configurations = dtype_int::force_configs(case);
    let configuration = configurations
        .iter()
        .find(|configuration| {
            configuration.available
                && configuration.name == *kernel
                && configuration.workers == Some(1)
                && configuration.configuration.is_some()
        })
        .ok_or_else(|| ValidationError::setup(format!("{kernel} has no listed serial schedule")))?;

    Ok(request.with_force_schedule(
        (kernel, version),
        (
            configuration
                .configuration
                .as_deref()
                .expect("selected schedule"),
            1,
        ),
    ))
}

#[cfg(test)]
mod tests;
