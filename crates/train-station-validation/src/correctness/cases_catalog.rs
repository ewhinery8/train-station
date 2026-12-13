//! Shipped operation names and the kernel paths the catalog registers for each.
//! Numeric cast paths include portable/SSE2/AVX2 registrations; per-pair eligibility is
//! checked by dtype_int before cloning forced cases. Copy/join transpose specialists are
//! filtered by live source geometry in training_paths; typed VJPs retain their seed identities.

use crate::ValidationError;

#[path = "cases/shipped.rs"]
mod shipped;
pub use shipped::shipped_operations;

pub(super) fn family_dtype(family: &str) -> &'static str {
    match family {
        "arange" | "randint" | "randperm" => "i64",
        family if extrema_base(family).is_some() || scan_base(family).is_some() => {
            if family.ends_with("_f64") {
                "f64"
            } else if family.ends_with("_bf16") {
                "bf16"
            } else {
                "f16"
            }
        }
        "logical_and" | "logical_or" | "logical_not" => "bool",
        family if super::dtype_f64::is_f64_family(family) => super::dtype_f64::row_dtype(family),
        family if super::dtype_int::is_int_family(family) => "i32",
        _ => "f32",
    }
}

/// Typed extrema use the same registered kernels as the F32 operation.
pub(super) fn extrema_base(family: &str) -> Option<&str> {
    ["_f64", "_f16", "_bf16"]
        .into_iter()
        .find_map(|suffix| family.strip_suffix(suffix))
        .filter(|base| {
            matches!(
                *base,
                "min" | "max" | "argmin" | "argmax" | "min_dim" | "max_dim" | "min_all" | "max_all"
            )
        })
}

/// Typed scans share operation identities; only F64 has separate kernel identities.
pub(super) fn scan_base(family: &str) -> Option<&str> {
    ["_f64", "_f16", "_bf16"]
        .into_iter()
        .find_map(|suffix| family.strip_suffix(suffix))
        .filter(|base| matches!(*base, "cumsum" | "cumprod"))
}

#[derive(Clone)]
pub(super) struct RegisteredPath {
    pub name: String,
    pub version: String,
    pub feature: Option<String>,
    pub domain: train_station::kernel::KernelDomain,
}

pub(super) fn registered_kernel_paths(
    operation: &str,
) -> Result<Vec<RegisteredPath>, ValidationError> {
    if operation == "cross_entropy_f64" {
        return registered_kernel_paths("cross_entropy");
    }
    if operation == "scaled_dot_product_attention_f64" {
        return registered_kernel_paths("attention_safe_softmax");
    }
    if let Some(base) = extrema_base(operation) {
        return registered_kernel_paths(base);
    }
    if let Some(base) = scan_base(operation) {
        if !operation.ends_with("_f64") {
            return registered_kernel_paths(base);
        }
        return Ok(kernel_catalog()?
            .get(base)
            .into_iter()
            .flatten()
            .filter(|path| path.name.contains("_f64_"))
            .cloned()
            .collect());
    }
    // These names identify the sole semantic alias route, not a compute kernel.
    // The view executor verifies that route separately from the real kernel trace.
    if matches!(operation, "select" | "unfold" | "index") {
        let name = match operation {
            "select" => "select_view",
            "unfold" => "unfold_view",
            _ => "index_view",
        };
        return Ok(vec![RegisteredPath {
            name: name.to_string(),
            version: "1.0.0".to_string(),
            feature: None,
            domain: train_station::kernel::KernelDomain::Any,
        }]);
    }

    let catalog_name = match operation {
        "copy" => "copy_f32",
        family if super::dtype_int::is_int_family(family) => {
            super::dtype_int::catalog_operation(family)
        }
        name => name,
    };

    let paths = kernel_catalog()?;
    // The F64 and integer kernels register under the operation they extend; each matrix reads
    // its own. The integer classifications share the F32 kernels (they read no element).

    let wide = |path: &RegisteredPath| {
        path.name.contains("_f64_")
            || path.name.ends_with("_wide_cpu")
            || path.name.ends_with("_cpu_typed")
            || path.name.contains("_cpu_typed_")
            || path.name.starts_with("pow_scalar_float_cpu_")
            || path.name == "copy_f64_cpu"
    };
    let integer =
        |path: &RegisteredPath| path.name.contains("_int_cpu_") || path.name.ends_with("_int_cpu");
    let integer_kernels = super::dtype_int::runs_integer_kernels(operation);

    if super::dtype_f64::is_f64_family(operation) {
        let base = operation.strip_suffix("_f64").unwrap_or(operation);
        let mut names = vec![base];
        if base != operation {
            names.push(operation);
        }
        let own = names
            .into_iter()
            .filter_map(|name| paths.get(name))
            .flatten()
            .filter(|path| {
                wide(path)
                    || (matches!(
                        base,
                        "bmm"
                            | "linear"
                            | "var"
                            | "std"
                            | "norm"
                            | "logsumexp"
                            | "softmax"
                            | "log_softmax"
                    ) && path.domain == train_station::kernel::KernelDomain::Any
                        && path.name.starts_with(&format!("{base}_cpu_")))
            })
            .cloned()
            .collect::<Vec<_>>();
        return Ok(own);
    }

    Ok(paths
        .get(catalog_name)
        .map(|found| {
            found
                .iter()
                // Logical truth-load paths serve numeric inputs; legacy forced rows are Bool.
                .filter(|path| !path.name.ends_with("_truth_cpu"))
                // Heterogeneous loads have their own mixed-pow witnesses.
                .filter(|path| path.name != "pow_mixed_cpu_portable")
                // The dtype-argument kernels admit only requests that carry `dtype=`; the
                // `<operation>_with_dtype` families own them.
                .filter(|path| !path.name.contains("_options_dtype_"))
                .filter(|path| !wide(path) && path.domain != train_station::kernel::KernelDomain::Complex)
                .filter(|path| integer(path) == integer_kernels)
                .cloned()
                .collect()
        })
        .unwrap_or_default())
}

/// Shared scalar incumbent and integer-only candidates of a paired or full extremum.
pub(super) fn registered_integer_overload_paths(
    operation: &str,
) -> Result<Vec<RegisteredPath>, ValidationError> {
    Ok(kernel_catalog()?
        .get(operation)
        .into_iter()
        .flatten()
        .filter(|path| path.name.ends_with("_cpu_scalar") || path.name.contains("_int_cpu_"))
        .cloned()
        .collect())
}

/// The F32 and F64 floating kernels registered under `operation`, without the integer kernels:
/// the lanes a comparison of a float with an integer or another float runs on, beside the
/// integer kernels its `_int` family owns.
pub(super) fn registered_float_paths(
    operation: &str,
) -> Result<Vec<RegisteredPath>, ValidationError> {
    Ok(kernel_catalog()?
        .get(operation)
        .map(|found| {
            found
                .iter()
                .filter(|path| {
                    !path.name.contains("_int_cpu_")
                        && !path.name.ends_with("_int_cpu")
                        && !path.name.contains("_options_dtype_")
                        && path.name != "pow_mixed_cpu_portable"
                        && path.domain != train_station::kernel::KernelDomain::Complex
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default())
}

fn kernel_catalog()
-> Result<&'static std::collections::HashMap<String, Vec<RegisteredPath>>, ValidationError> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static PATHS: OnceLock<HashMap<String, Vec<RegisteredPath>>> = OnceLock::new();
    if let Some(paths) = PATHS.get() {
        return Ok(paths);
    }

    let runtime = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .map_err(|error| ValidationError::setup(error.to_string()))?
        .build()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let mut paths: HashMap<String, Vec<RegisteredPath>> = HashMap::new();
    for kernel in runtime.catalog().kernels() {
        let identity = RegisteredPath {
            name: kernel.identity().name.to_string(),
            version: kernel.identity().version.to_string(),
            feature: kernel.feature().map(|feature| feature.name().to_string()),
            domain: kernel.domain(),
        };
        let entry = paths
            .entry(kernel.operation().name.to_string())
            .or_default();

        if !entry
            .iter()
            .any(|path| path.name == identity.name && path.version == identity.version)
        {
            entry.push(identity);
        }
    }

    Ok(PATHS.get_or_init(|| paths))
}

pub(super) fn host_has_feature(feature: Option<&str>) -> bool {
    let Some(feature) = feature else {
        return true;
    };
    let host = train_station::runtime::CpuFeatures::detect();
    match feature {
        "avx512f" => host.avx512f(),
        "avx2" => host.avx2(),
        "sse2" => host.sse2(),
        "fma" => host.fma() && host.avx2(),
        _ => true,
    }
}

/// Complex-only inventory, independent of kernel naming conventions.
pub(super) fn registered_complex_kernel_paths(
    operation: &str,
) -> Result<Vec<RegisteredPath>, ValidationError> {
    Ok(kernel_catalog()?
        .get(operation)
        .into_iter()
        .flatten()
        .filter(|path| path.domain == train_station::kernel::KernelDomain::Complex)
        .cloned()
        .collect())
}

#[cfg(test)]
mod tests;
