//! Forced kernels and schedules of the integer arithmetic, comparison and classification
//! families, read from the kernels themselves.
//!
//! The F32 invariance catalog queries each kernel with an F32 signature, which an integer
//! kernel refuses; this module asks every kernel with the signature the case really produces
//! (operands promoted to one packed dtype, a packed output) and keeps the paths that serve it.

use train_station::dtype::DtypeIdentity;
use train_station::operation::Promotion;
use train_station::tensor::Layout;
use train_station::{BOOL_DTYPE, F32_DTYPE, I64_DTYPE};

use crate::correctness::cases::SeedCase;
use crate::correctness::cases_catalog::{
    RegisteredPath, host_has_feature, registered_float_paths, registered_kernel_paths,
};
use crate::correctness::dtype_int::binary::Op;
use crate::correctness::dtype_int::force_probes::{Call, probes};
use crate::correctness::oracle::ForceConfig;

/// The call a case makes of its kernel, or `None` when the family has no integer kernel call
/// (a mask composite is observed through its comparison, whose operands are the position
/// vectors reshaped).
fn call_of(case: &SeedCase) -> Option<Call> {
    if case.family == "logsumexp_int" {
        let input = case.fixture.import().ok()?.into_iter().next()?;
        let shape = match super::expected(case)? {
            super::Expect::Value { shape, .. } => shape,
            super::Expect::Error { .. } => return None,
        };
        return Some(Call {
            inputs: vec![(input.layout().clone(), input.dtype().identity())],
            output: (Layout::from_shape(&shape, 4).ok()?, F32_DTYPE.identity()),
        });
    }

    let tensors = case.fixture.import().ok()?;
    let packed = |shape: &[usize], dtype: &train_station::Dtype| {
        Layout::from_shape(shape, dtype.element_stride()).ok()
    };

    if case.family == "cast_int" {
        let input = tensors.first()?;
        let code = u32::from_le_bytes(case.attributes.get(..4)?.try_into().ok()?);
        let target = crate::fixture::FixtureDtype::coded(code)?;
        return Some(Call {
            inputs: vec![(input.layout().clone(), input.dtype().identity())],
            output: (
                Layout::from_shape(input.shape(), target.width).ok()?,
                DtypeIdentity {
                    name: target.name,
                    version: "1.0.0",
                },
            ),
        });
    }

    if case.family == "causal_mask_int" {
        let (rows, columns) = (tensors[0].numel(), tensors[1].numel());
        let dtype = tensors[0].dtype();
        return Some(Call {
            inputs: vec![
                (packed(&[rows, 1], dtype)?, dtype.identity()),
                (packed(&[1, columns], dtype)?, dtype.identity()),
            ],
            output: (
                packed(&[rows, columns], &BOOL_DTYPE)?,
                BOOL_DTYPE.identity(),
            ),
        });
    }

    if case.family == "pow_int" || case.family == "pow_scalar_int" {
        let input = tensors.first()?;
        let dtype = input.dtype();

        if case.family == "pow_scalar_int" && case.attributes.len() == 8 {
            return Some(Call {
                inputs: vec![(packed(input.shape(), &F32_DTYPE)?, F32_DTYPE.identity())],
                output: (packed(input.shape(), &F32_DTYPE)?, F32_DTYPE.identity()),
            });
        }

        let shape = if case.family == "pow_int" {
            let right = tensors.get(1)?;
            broadcast(input.shape(), right.shape())
        } else {
            input.shape().to_vec()
        };

        let mut inputs = vec![(input.layout().clone(), dtype.identity())];
        if case.family == "pow_int" {
            let right = &tensors[1];
            inputs.push((right.layout().clone(), right.dtype().identity()));
        }

        return Some(Call {
            inputs,
            output: (packed(&shape, dtype)?, dtype.identity()),
        });
    }

    if super::promoted_pair::is_family(&case.family) {
        let [left, right] = tensors.as_slice() else {
            return None;
        };
        let shape = broadcast(left.shape(), right.shape());
        return Some(Call {
            inputs: vec![
                (left.layout().clone(), left.dtype().identity()),
                (right.layout().clone(), right.dtype().identity()),
            ],
            output: (packed(&shape, &F32_DTYPE)?, F32_DTYPE.identity()),
        });
    }

    if super::unary::is_family(&case.family) || super::promoted::base(&case.family).is_some() {
        // The input dtype is kept (`reciprocal` converts to F32 in the load): the kernel reads
        // the input's own layout and writes a packed output.
        let input = tensors.first()?;

        if matches!(case.family.as_str(), "square_int" | "clamp_int")
            && input.dtype().identity() == BOOL_DTYPE.identity()
        {
            // Both method boundaries materialize a packed I64 cast before their integer op.
            let layout = packed(input.shape(), &I64_DTYPE)?;
            return Some(Call {
                inputs: vec![(layout.clone(), I64_DTYPE.identity())],
                output: (layout, I64_DTYPE.identity()),
            });
        }

        let output =
            if case.family == "reciprocal_int" || super::promoted::base(&case.family).is_some() {
                (packed(input.shape(), &F32_DTYPE)?, F32_DTYPE.identity())
            } else {
                (input_packed(input)?, input.dtype().identity())
            };
        return Some(Call {
            inputs: vec![(input.layout().clone(), input.dtype().identity())],
            output,
        });
    }

    if super::contraction::is_family(&case.family) {
        let input = tensors.first()?;
        return Some(Call {
            inputs: tensors
                .iter()
                .map(|tensor| (tensor.layout().clone(), tensor.dtype().identity()))
                .collect(),
            output: (
                packed(input.shape(), input.dtype())?,
                input.dtype().identity(),
            ),
        });
    }

    if case.family.ends_with("_int") && Op::of_family(&case.family).is_none() {
        let input = tensors.first()?;
        return Some(Call {
            inputs: vec![(input.layout().clone(), input.dtype().identity())],
            output: (packed(input.shape(), &BOOL_DTYPE)?, BOOL_DTYPE.identity()),
        });
    }

    let op = Op::of_family(&case.family)?;
    let runtime = train_station::default_runtime().ok()?;
    let catalog = runtime.catalog();
    let dtype_named = |identity: DtypeIdentity| {
        catalog
            .dtypes()
            .iter()
            .find(|dtype| dtype.identity() == identity)
    };

    if op == Op::Not {
        let input = tensors.first()?;
        return Some(Call {
            inputs: vec![(input.layout().clone(), input.dtype().identity())],
            output: (input_packed(input)?, input.dtype().identity()),
        });
    }

    let [left, right] = &tensors[..] else {
        return None;
    };
    let (first, second) = (left.dtype().identity(), right.dtype().identity());

    // A true division of a mixed pair converts both operands to F32 and runs the F32 kernel; a
    // rank-zero operand does not outrank a dimensioned one inside its category.
    let promotion = if op == Op::Div {
        Promotion::PairwiseQuotient
    } else if op.shifts() {
        Promotion::PairwiseShift
    } else {
        Promotion::Pairwise
    };

    let promoted = catalog.result_dtype(
        promotion,
        [(first, left.rank() == 0), (second, right.rank() == 0)],
    )?;
    let dtype = dtype_named(promoted)?;

    let operand = |tensor: &train_station::Tensor| {
        if tensor.dtype().identity() == promoted {
            Some((tensor.layout().clone(), promoted))
        } else {
            Some((packed(tensor.shape(), dtype)?, promoted))
        }
    };

    let shape = broadcast(left.shape(), right.shape());
    let (output, output_dtype) = if op.compares() {
        (packed(&shape, &BOOL_DTYPE)?, BOOL_DTYPE.identity())
    } else if op == Op::Div {
        (packed(&shape, &F32_DTYPE)?, F32_DTYPE.identity())
    } else if promoted == BOOL_DTYPE.identity() {
        (packed(&shape, &BOOL_DTYPE)?, BOOL_DTYPE.identity())
    } else {
        (packed(&shape, dtype)?, promoted)
    };

    Some(Call {
        inputs: vec![operand(left)?, operand(right)?],
        output: (output, output_dtype),
    })
}

/// A packed layout for a tensor's shape and dtype.
fn input_packed(tensor: &train_station::Tensor) -> Option<Layout> {
    Layout::from_shape(tensor.shape(), tensor.dtype().element_stride()).ok()
}

pub(super) fn broadcast(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|axis| {
            let pick = |shape: &[usize]| {
                (axis + shape.len() >= rank).then(|| shape[axis + shape.len() - rank])
            };
            match (pick(left), pick(right)) {
                (Some(left_extent), Some(right_extent)) => {
                    if left_extent == 1 {
                        right_extent
                    } else {
                        left_extent
                    }
                }
                (Some(extent), None) | (None, Some(extent)) => extent,
                (None, None) => 1,
            }
        })
        .collect()
}

/// Whether the registered kernel `path` accepts the call of `case` (the lane table of the
/// library decides which widths the vector lane serves).
pub(in crate::correctness) fn serves(case: &SeedCase, path: &RegisteredPath) -> bool {
    if case.family == "logsumexp_int" {
        return super::logsumexp::force_configs(case)
            .iter()
            .any(|config| config.name == path.name);
    }

    if case.family == "cast_int" {
        return call_of(case).is_some_and(|call| {
            cast_paths(call.inputs[0].1.name, call.output.1.name)
                .iter()
                .any(|(name, available)| {
                    *name == path.name && (!host_has_feature(path.feature.as_deref()) || *available)
                })
        });
    }
    if super::reduce::is_family(&case.family)
        || super::scan::is_family(&case.family)
        || super::contraction::is_family(&case.family)
        || super::extrema::is_family(&case.family)
    {
        return force_configs(case)
            .iter()
            .any(|config| config.name == path.name);
    }

    let Some(call) = call_of(case) else {
        return true;
    };
    probes(&case.family)
        .into_iter()
        .find(|(name, _)| *name == path.name)
        .is_none_or(|(_, probe)| probe(&call, 1).0)
}

/// Every force configuration of the case: each registered kernel that serves it, and each
/// schedule it lists at 1, 2 and 4 workers when the host can run it.
pub(in crate::correctness) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    if case.family == "logsumexp_int" {
        return super::logsumexp::force_configs(case);
    }

    if super::reduce::is_family(&case.family) {
        return super::reduce::force_configs(case);
    }

    if super::scan::is_family(&case.family) {
        return super::scan::force_configs(case);
    }

    if super::contraction::is_family(&case.family) {
        return super::contraction::force_configs(case);
    }

    if super::extrema::is_family(&case.family) {
        return super::extrema::force_configs(case);
    }

    let Some(call) = call_of(case) else {
        return Vec::new();
    };

    if case.family == "cast_int" {
        return cast_configs(call.inputs[0].1.name, call.output.1.name, &call.inputs[0].0);
    }

    configs_for_call(&case.family, &call, 4)
}

/// Finite numeric conversion pairs, matching `ops::cast::numeric_simd::entry`.
/// F16C is independent of the catalog's AVX2/FMA feature label.
fn cast_paths(source: &str, target: &str) -> Vec<(&'static str, bool)> {
    if source == target || matches!((source, target), ("f32", "f64") | ("f64", "f32")) {
        return Vec::new();
    }
    let host = train_station::runtime::CpuFeatures::detect();
    let mut paths = vec![("cast_cpu_portable", true)];

    if source == "i32" && matches!(target, "f32" | "f64") {
        paths.push(("cast_cpu_sse", host.sse2()));
    }

    let half = matches!((source, target), ("f32", "f16") | ("f16", "f32"));
    let vector = half
        || matches!(
            (source, target),
            ("i32", "f32" | "f64" | "i64")
                | ("f32", "i32" | "bf16")
                | ("bf16", "f32")
                | ("bool" | "u8", "u16" | "i16" | "u32" | "i32" | "u64" | "i64")
                | ("i8", "i16" | "i32" | "i64")
                | ("u16", "u32" | "i32" | "u64" | "i64")
                | ("i16", "i32" | "i64")
                | ("u32", "u64" | "i64")
        );

    if vector {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let half_available = !half || std::is_x86_feature_detected!("f16c");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let half_available = false;
        paths.push(("cast_cpu_avx2", host.avx2() && host.fma() && half_available));
    }

    paths
}

/// Numeric paths and scalar-cleanup schedules for the live source layout.
pub(in crate::correctness) fn cast_configs(
    source: &str,
    target: &str,
    input: &Layout,
) -> Vec<ForceConfig> {
    let mut configs = Vec::new();
    let width = crate::fixture::width_of_name(target);
    let traffic = (input.numel() as u64).saturating_mul((input.element_stride() + width) as u64);

    #[cfg(feature = "parallel")]
    let limit = {
        let runtime = train_station::default_runtime().expect("default validation runtime");
        let hardware = runtime.cpu_executor().hardware();
        hardware
            .physical_core_count()
            .unwrap_or(hardware.logical_processor_count())
            .clamp(1, 4)
    };
    #[cfg(not(feature = "parallel"))]
    let limit = 1;

    for (name, available) in cast_paths(source, target) {
        configs.push(ForceConfig::path(name, "1.0.0", available));
        if !available {
            continue;
        }

        let strided = input.numel() != 0 && !input.is_contiguous();
        configs.push(ForceConfig::scheduled(
            name,
            "1.0.0",
            (
                if strided {
                    "strided-direct-serial"
                } else {
                    "serial-scalar-cleanup"
                }
                .into(),
                1,
            ),
        ));

        if strided || input.numel() == 0 {
            continue;
        }

        // NumericCastKernel uses bandwidth_teams: 64 KiB of issued bytes per worker.
        for workers in [2, 4] {
            if workers <= limit && traffic >= 64 * 1024 * u64::from(workers) {
                configs.push(ForceConfig::scheduled(
                    name,
                    "1.0.0",
                    (format!("team{workers}-scalar-cleanup"), workers),
                ));
            }
        }
    }

    configs
}

/// Force configurations of the classification families (`isfinite`, `isnan`, `isinf`), which
/// the catalog cannot enumerate from the fixture alone: the call carries the input's actual
/// dtype and a Bool output.
pub(in crate::correctness) fn classification_configs(
    family: &str,
    fixture: &crate::fixture::Fixture,
    limit: u32,
) -> Vec<ForceConfig> {
    let Ok(tensors) = fixture.import() else {
        return Vec::new();
    };
    let [input] = tensors.as_slice() else {
        return Vec::new();
    };
    let Ok(output) = Layout::from_shape(input.shape(), BOOL_DTYPE.element_stride()) else {
        return Vec::new();
    };

    let call = Call {
        inputs: vec![(input.layout().clone(), input.dtype().identity())],
        output: (output, BOOL_DTYPE.identity()),
    };

    configs_for_call(&format!("{family}_int"), &call, limit.clamp(1, 4))
}

/// The actual promoted kernel result dtype, including empty outputs.
pub(in crate::correctness) fn result_dtype(case: &SeedCase) -> Option<&'static str> {
    call_of(case).map(|call| call.output.1.name)
}

/// Catalog paths for the promoted signature, before host-feature classification.
pub(in crate::correctness) fn paths_for_case(
    case: &SeedCase,
) -> Result<Vec<RegisteredPath>, crate::ValidationError> {
    match call_of(case) {
        Some(call) => paths_for_call(&case.family, &call),
        None => registered_kernel_paths(&case.family),
    }
}

fn paths_for_call(
    family: &str,
    call: &Call,
) -> Result<Vec<RegisteredPath>, crate::ValidationError> {
    if let Some(op) =
        Op::of_family(family).filter(|op| op.compares() || super::float_quotient::judges(*op))
        && let Some((_, dtype)) = call.inputs.first()
        && matches!(dtype.name, "f32" | "f64")
    {
        return Ok(registered_float_paths(op.base())?
            .into_iter()
            .filter(|path| path.name.contains("_f64_") == (dtype.name == "f64"))
            .collect());
    }

    registered_kernel_paths(family)
}

fn configs_for_call(family: &str, call: &Call, limit: u32) -> Vec<ForceConfig> {
    let mut configs = Vec::new();
    let paths = if family == "div_floor_int" {
        paths_for_call(family, call)
    } else {
        registered_kernel_paths(family).map(|mut paths| {
            if let Some(op) = Op::of_family(family)
                .filter(|op| op.compares() || super::float_quotient::judges(*op))
                && let Ok(lanes) = registered_float_paths(op.base())
            {
                paths.extend(lanes);
            }
            paths
        })
    };

    let Ok(paths) = paths else {
        return configs;
    };

    for path in paths {
        let Some((_, probe)) = probes(family)
            .into_iter()
            .find(|(name, _)| *name == path.name)
        else {
            continue;
        };

        let available = host_has_feature(path.feature.as_deref());
        let (serves, schedules) = probe(call, limit);

        if !serves && available {
            continue;
        }
        if !available || !is_vector_candidate(&path.name) {
            configs.push(ForceConfig::path(&path.name, &path.version, available));
        }
        if !available {
            continue;
        }

        configs.extend(
            schedules
                .into_iter()
                .map(|schedule| ForceConfig::scheduled(&path.name, &path.version, schedule)),
        );
    }

    configs
}

/// These candidates expose only explicit force schedules, never an automatic kernel row.
pub(in crate::correctness) fn is_vector_candidate(path: &str) -> bool {
    [
        "abs", "neg", "sign", "square", "relu", "clamp", "maximum", "minimum",
    ]
    .iter()
    .any(|family| {
        path.strip_prefix(family)
            .is_some_and(|suffix| matches!(suffix, "_int_cpu_sse" | "_int_cpu_avx2"))
    })
}

#[cfg(test)]
mod tests;
