//! Configuration names read from registered kernels, not copied size caps.

mod kernels;
#[cfg(test)]
mod tests;
use super::{ForceConfig, feature_available};
use crate::ValidationError;
#[cfg(test)]
use crate::correctness::cases::registered_kernel_paths;
use crate::correctness::oracle::types::is_convolution_family;
use crate::fixture::Fixture;
use kernels::listed;
use kernels::{is_mask_reduction, listed_for};
pub(super) use kernels::{names_of_attr, reduction_schedules};
#[cfg(test)]
use train_station::Tensor;
use train_station::tensor::Layout;

/// Large extent so the kernel's own team policy emits every schedule it stores.
/// Not a copy of the kernel's issued-byte threshold.
#[cfg(test)]
const PROBE_EXTENT: usize = 1 << 18;

pub(super) fn force_configs(
    family: &str,
    max_workers: u32,
    fixture: &Fixture,
    attributes: &[u8],
) -> Result<Vec<ForceConfig>, ValidationError> {
    let paths = crate::correctness::training_paths::paths(family, fixture, attributes)?;
    let limit = max_workers.clamp(1, 4);
    let host = train_station::runtime::CpuFeatures::detect();

    let integer_extrema = matches!(
        family,
        "min" | "max" | "argmin" | "argmax" | "min_dim" | "max_dim" | "min_all" | "max_all"
    ) && fixture.bases().first().is_some_and(|base| {
        matches!(
            base.dtype(),
            "bool" | "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "i128" | "u128"
        )
    });

    let mut configs = Vec::new();
    for path in paths {
        let available = feature_available(&path, &host);

        // Force-only bodies need a concrete schedule. An unconfigured vector alias
        // can be ineligible while every concrete body is runnable.
        // Enumerate all concrete schedules, retaining absent-ISA markers.
        let schedule_only = is_convolution_family(family)
            || path.name.starts_with("matmul_complex_packed_")
            || (matches!(
                family,
                "abs" | "neg" | "sign" | "square" | "relu" | "clamp" | "maximum" | "minimum"
            ) && (path.name.ends_with("_int_cpu_sse") || path.name.ends_with("_int_cpu_avx2")))
            || (integer_extrema && !path.name.ends_with("_cpu_scalar"));

        if !schedule_only || !available {
            configs.push(ForceConfig {
                name: path.name.clone(),
                version: path.version.clone(),
                configuration: None,
                workers: None,
                available,
            });
        }

        if !available {
            continue;
        }

        let listed = if path.name.starts_with("attention_softmax_cpu_") {
            super::attention::schedules(&path.name, fixture, limit)
        } else if path.name.starts_with("matmul_complex_packed_") {
            super::complex_matmul::schedules(&path.name, fixture, limit)
        } else if path.name.starts_with("conv1d_") || path.name.starts_with("conv2d_") {
            super::conv::schedules(&path.name, fixture, attributes, limit)
        } else if super::reduce::is_reduction_path(&path.name) {
            super::reduce::schedules(&path.name, fixture, attributes, limit)
        } else if super::copy_tiles::is_path(&path.name) {
            super::copy_tiles::schedules(&path.name, fixture, attributes, limit)
        } else if super::select::is_select_path(&path.name) {
            super::select::schedules(&path.name, fixture, attributes, limit)
        } else if super::stats::is_stats_path(&path.name) {
            super::stats::schedules(&path.name, fixture, attributes, limit)
        } else if family == "cross_entropy" {
            super::cross_entropy::schedules(&path.name, fixture, attributes, limit)
        } else if matches!(family, "softmax" | "log_softmax" | "logsumexp") {
            super::softmax_rows::schedules(&path.name, fixture, attributes, limit)
        } else {
            schedules(&path.name, fixture, limit)
        };

        for (configuration, workers) in listed {
            configs.push(ForceConfig {
                name: path.name.clone(),
                version: path.version.clone(),
                configuration: Some(configuration),
                workers: Some(workers),
                available: true,
            });
        }
    }

    Ok(configs)
}

fn schedules(path: &str, fixture: &Fixture, limit: u32) -> Vec<(String, u32)> {
    let Ok(actual) = fixture_layouts(path, fixture) else {
        return Vec::new();
    };

    if is_mask_reduction(path)
        || path.starts_with("pow_cpu_")
        || path.starts_with("div_cpu_")
        || path.starts_with("lerp_cpu_")
        || path.starts_with("addcmul_cpu_")
        || path.starts_with("addcdiv_cpu_")
        || path.starts_with("maximum_cpu_")
        || path.starts_with("minimum_cpu_")
        || path.starts_with("pow_scalar_float_cpu_")
        || path.starts_with("bmm_cpu_")
        || path.starts_with("linear_cpu_")
        || path.starts_with("cumsum_")
        || path.starts_with("cumprod_")
    {
        let dtype = fixture
            .import()
            .ok()
            .and_then(|tensors| tensors.first().map(|tensor| tensor.dtype().identity()));
        if let Some(dtype) = dtype {
            return listed_for(path, (&actual.0, dtype), &actual.1, limit);
        }
    }

    listed(path, &actual.0, &actual.1, limit)
}

#[cfg(test)]
fn same_pattern(fixture: &(Vec<Layout>, Layout), probe: &(Vec<Layout>, Layout)) -> bool {
    if fixture.0.len() != probe.0.len() {
        return false;
    }
    fixture
        .0
        .iter()
        .chain(std::iter::once(&fixture.1))
        .zip(probe.0.iter().chain(std::iter::once(&probe.1)))
        .all(|(left, right)| {
            left.element_stride() == right.element_stride()
                && left.shape().len() == right.shape().len()
                && left
                    .shape()
                    .iter()
                    .zip(right.shape())
                    .all(|(left_dim, right_dim)| right_dim >= left_dim)
                && left
                    .byte_strides()
                    .iter()
                    .zip(right.byte_strides())
                    .all(|(left_stride, right_stride)| (*left_stride == 0) == (*right_stride == 0))
        })
}

#[cfg(test)]
fn advertised(path: &str, limit: u32) -> Vec<(String, u32)> {
    let mut names = Vec::new();
    for probe in probes(path) {
        for item in listed(path, &probe.0, &probe.1, limit) {
            if !names
                .iter()
                .any(|(name, workers)| name == &item.0 && *workers == item.1)
            {
                names.push(item);
            }
        }
    }

    names
}

#[cfg(test)]
pub(super) fn advertised_labels(family: &str, limit: u32) -> Result<Vec<String>, ValidationError> {
    let host = train_station::runtime::CpuFeatures::detect();
    let mut labels = Vec::new();
    for path in registered_kernel_paths(family)? {
        if !super::feature_available(&path, &host) {
            continue;
        }
        for (name, workers) in advertised(&path.name, limit) {
            let label = format!("{}:{name}:w{workers}", path.name);
            if !labels.contains(&label) {
                labels.push(label);
            }
        }
    }

    Ok(labels)
}

#[cfg(test)]
pub(super) fn ledger_gaps(required: &[String], compared: &[String]) -> Vec<String> {
    required
        .iter()
        .filter(|name| !compared.contains(name))
        .cloned()
        .collect()
}

/// Advertised family configurations absent from this fixture's legal schedules.
#[cfg(test)]
pub(super) fn coverage_missing(
    family: &str,
    fixture: &Fixture,
    limit: u32,
) -> Result<Vec<String>, ValidationError> {
    let host = train_station::runtime::CpuFeatures::detect();
    let mut missing = Vec::new();
    for path in registered_kernel_paths(family)? {
        if !super::feature_available(&path, &host) {
            continue;
        }

        let Ok(actual) = fixture_layouts(&path.name, fixture) else {
            continue;
        };

        let legal = schedules(&path.name, fixture, limit);
        let matched = probes(&path.name)
            .into_iter()
            .filter(|probe| same_pattern(&actual, probe))
            .flat_map(|probe| listed(&path.name, &probe.0, &probe.1, limit))
            .collect::<Vec<_>>();

        for (name, workers) in matched {
            if legal
                .iter()
                .any(|(legal_name, legal_workers)| legal_name == &name && *legal_workers == workers)
            {
                continue;
            }

            let label = format!("{}:{name}:w{workers}", path.name);
            if !missing.contains(&label) {
                missing.push(label);
            }
        }
    }

    Ok(missing)
}

#[cfg(test)]
fn probes(path: &str) -> Vec<(Vec<Layout>, Layout)> {
    if path.starts_with("sum_cpu_") {
        let (inputs, _) = unary_layout(PROBE_EXTENT);
        let output = output_layout(path, &inputs);
        return vec![(inputs, output)];
    }
    if path.starts_with("matmul_cpu_") {
        return vec![matmul_layout()];
    }
    if path.starts_with("bmm_cpu_") {
        return vec![bmm_layout()];
    }
    if path.starts_with("linear_cpu_") {
        return vec![linear_layout()];
    }

    let mut probes = vec![
        binary_layout(&[PROBE_EXTENT], &[PROBE_EXTENT]),
        unary_layout(PROBE_EXTENT),
    ];
    if let Some(splat) = broadcast_binary(&[1], &[PROBE_EXTENT]) {
        probes.push(splat);
    }
    if let Some(row) = broadcast_binary(&[1, PROBE_EXTENT], &[8, PROBE_EXTENT]) {
        probes.push(row);
    }
    if let Some(inner) = broadcast_binary(&[4, 1, PROBE_EXTENT], &[4, 8, PROBE_EXTENT]) {
        probes.push(inner);
    }
    if let Some(strided) = strided_binary() {
        probes.push(strided);
    }

    if bool_result(path) {
        return probes
            .into_iter()
            .map(|(inputs, _)| {
                let output = output_layout(path, &inputs);
                (inputs, output)
            })
            .collect();
    }

    probes
}

fn fixture_layouts(
    path: &str,
    fixture: &Fixture,
) -> Result<(Vec<Layout>, Layout), ValidationError> {
    let tensors = fixture.import().map_err(|error| {
        crate::ValidationError::new(crate::ValidationErrorKind::Setup, error.to_string())
    })?;

    if tensors.is_empty() {
        return Err(crate::ValidationError::new(
            crate::ValidationErrorKind::Setup,
            "invariance fixture has no inputs",
        ));
    }

    let mut inputs = Vec::new();
    for tensor in &tensors {
        inputs.push(tensor.layout().clone());
    }

    let output = output_layout(path, &inputs);

    Ok((inputs, output))
}

fn output_layout(path: &str, inputs: &[Layout]) -> Layout {
    if path.starts_with("sum_cpu_") {
        return Layout::scalar(4).expect("scalar layout");
    }

    let width = if bool_result(path) {
        1
    } else if path.starts_with("pow_cpu_")
        || path.starts_with("div_cpu_")
        || path.starts_with("lerp_cpu_")
        || path.starts_with("addcmul_cpu_")
        || path.starts_with("addcdiv_cpu_")
        || path.starts_with("maximum_cpu_")
        || path.starts_with("minimum_cpu_")
        || path.starts_with("pow_scalar_float_cpu_")
        || path.starts_with("bmm_cpu_")
        || path.starts_with("linear_cpu_")
        || path.starts_with("cumsum_")
        || path.starts_with("cumprod_")
    {
        inputs[0].element_stride()
    } else {
        4
    };

    let shape = if is_mask_reduction(path) {
        // The enumeration reduces the last axis (see `reduction_schedules`).
        let input = inputs[0].shape();
        input[..input.len().saturating_sub(1)].to_vec()
    } else if path.starts_with("bmm_cpu_") && inputs.len() == 2 {
        bmm_out(inputs[0].shape(), inputs[1].shape())
    } else if path.starts_with("linear_cpu_") && inputs.len() >= 2 {
        linear_out(inputs[0].shape(), inputs[1].shape())
    } else if path.starts_with("addcmul_cpu_") || path.starts_with("addcdiv_cpu_") {
        inputs.iter().fold(Vec::new(), |shape, input| {
            broadcast_shape(&shape, input.shape())
        })
    } else if inputs.len() == 2 && !path.starts_with("matmul_cpu_") {
        broadcast_shape(inputs[0].shape(), inputs[1].shape())
    } else {
        inputs[0].shape().to_vec()
    };

    Layout::from_shape(&shape, width).expect("output layout")
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    let mut shape = vec![1usize; rank];

    for (index, dim) in left.iter().rev().enumerate() {
        shape[rank - 1 - index] = *dim;
    }

    for (index, dim) in right.iter().rev().enumerate() {
        let slot = &mut shape[rank - 1 - index];
        if *slot == 1 {
            *slot = *dim;
        }
    }

    shape
}

fn bool_result(path: &str) -> bool {
    path.starts_with("eq_cpu_")
        || path.starts_with("ne_cpu_")
        || path.starts_with("lt_cpu_")
        || path.starts_with("le_cpu_")
        || path.starts_with("gt_cpu_")
        || path.starts_with("ge_cpu_")
        || path.starts_with("logical_")
        || is_mask_reduction(path)
        || path.starts_with("isfinite_cpu_")
        || path.starts_with("isnan_cpu_")
        || path.starts_with("isinf_cpu_")
}

#[cfg(test)]
fn unary_layout(extent: usize) -> (Vec<Layout>, Layout) {
    let tensor = Tensor::zeros(&[extent]).expect("probe layout");

    (vec![tensor.layout().clone()], tensor.layout().clone())
}

#[cfg(test)]
fn binary_layout(left: &[usize], right: &[usize]) -> (Vec<Layout>, Layout) {
    let output_shape = right;
    let left = Tensor::zeros(left).expect("probe layout");
    let right = Tensor::zeros(output_shape).expect("probe layout");
    let output = Tensor::zeros(output_shape).expect("probe layout");

    (
        vec![left.layout().clone(), right.layout().clone()],
        output.layout().clone(),
    )
}

#[cfg(test)]
fn broadcast_binary(left: &[usize], out: &[usize]) -> Option<(Vec<Layout>, Layout)> {
    let left = Tensor::zeros(left).ok()?.expand(out).ok()?;
    let right = Tensor::zeros(out).ok()?;
    let output = Tensor::zeros(out).ok()?;

    Some((
        vec![left.layout().clone(), right.layout().clone()],
        output.layout().clone(),
    ))
}

fn bmm_out(left: &[usize], right: &[usize]) -> Vec<usize> {
    if left.len() == 3 && right.len() == 3 && left[0] == right[0] && left[2] == right[1] {
        vec![left[0], left[1], right[2]]
    } else {
        left.to_vec()
    }
}

fn linear_out(input: &[usize], weight: &[usize]) -> Vec<usize> {
    if input.is_empty() {
        return input.to_vec();
    }

    let mut shape = input[..input.len() - 1].to_vec();
    if weight.len() == 2 {
        shape.push(weight[0]);
    }

    shape
}

#[cfg(test)]
fn bmm_layout() -> (Vec<Layout>, Layout) {
    let left = Tensor::zeros(&[8, 64, 64]).expect("probe layout");
    let right = Tensor::zeros(&[8, 64, 64]).expect("probe layout");
    let output = Tensor::zeros(&[8, 64, 64]).expect("probe layout");

    (
        vec![left.layout().clone(), right.layout().clone()],
        output.layout().clone(),
    )
}

#[cfg(test)]
fn linear_layout() -> (Vec<Layout>, Layout) {
    let input = Tensor::zeros(&[128, 64]).expect("probe layout");
    let weight = Tensor::zeros(&[64, 64]).expect("probe layout");
    let output = Tensor::zeros(&[128, 64]).expect("probe layout");

    (
        vec![input.layout().clone(), weight.layout().clone()],
        output.layout().clone(),
    )
}

#[cfg(test)]
fn matmul_layout() -> (Vec<Layout>, Layout) {
    let left = Tensor::zeros(&[128, 128]).expect("probe layout");
    let right = Tensor::zeros(&[128, 128]).expect("probe layout");
    let output = Tensor::zeros(&[128, 128]).expect("probe layout");

    (
        vec![left.layout().clone(), right.layout().clone()],
        output.layout().clone(),
    )
}

#[cfg(test)]
fn strided_binary() -> Option<(Vec<Layout>, Layout)> {
    let base = Tensor::zeros(&[32, PROBE_EXTENT]).ok()?;
    let left = base.transpose(0, 1).ok()?;
    let right = Tensor::zeros(&[PROBE_EXTENT, 32]).ok()?;
    let output = Tensor::zeros(&[PROBE_EXTENT, 32]).ok()?;

    Some((
        vec![left.layout().clone(), right.layout().clone()],
        output.layout().clone(),
    ))
}
