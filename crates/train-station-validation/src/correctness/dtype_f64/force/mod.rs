//! Forced kernel and schedule names of the F64 kernels, read from the kernels themselves.
//!
//! The F32 invariance catalog queries each kernel with an F32 signature; the F64 kernels
//! refuse that signature, so this module asks them with the signature they serve.

use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, F64_DTYPE};

use crate::correctness::cases::registered_kernel_paths;
use crate::correctness::cases_catalog::host_has_feature;
use crate::correctness::oracle::{ForceConfig, keeps_concrete_schedules, listed_schedules};
use crate::worker::CandidateAttributes;
use crate::{Fixture, ValidationError};

mod copy;
mod kernel_sets;

use self::kernel_sets::{f32_schedules, schedules};

struct Signature {
    inputs: Vec<(Layout, bool)>,
    output: (Layout, bool),
}

fn isa_of(path: &str) -> u8 {
    if path.contains("avx512") {
        3
    } else if path.contains("avx2") {
        2
    } else if path.contains("sse") {
        1
    } else {
        0
    }
}

fn spec(layout: &Layout, wide: bool) -> TensorSpec<&Layout> {
    TensorSpec {
        dtype: if wide { F64_DTYPE } else { F32_DTYPE }.identity(),
        layout,
        device: CPU_DEVICE,
    }
}

fn broadcast(shapes: &[&[usize]]) -> Vec<usize> {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap_or(0);
    let mut out = vec![1usize; rank];
    for shape in shapes {
        let lead = rank - shape.len();
        for (axis, dim) in shape.iter().enumerate() {
            if out[lead + axis] == 1 {
                out[lead + axis] = *dim;
            }
        }
    }

    out
}

fn matmul_shape(left: &[usize], right: &[usize]) -> Vec<usize> {
    let left: Vec<usize> = if left.len() == 1 {
        vec![1, left[0]]
    } else {
        left.to_vec()
    };
    let right: Vec<usize> = if right.len() == 1 {
        vec![right[0], 1]
    } else {
        right.to_vec()
    };

    let batch = broadcast(&[&left[..left.len() - 2], &right[..right.len() - 2]]);
    let mut shape = batch;
    shape.push(left[left.len() - 2]);
    shape.push(right[right.len() - 1]);

    shape
}

/// The call signature of a fixture, with promoted operands as packed F64 (what the kernel sees).
fn signature(family: &str, fixture: &Fixture) -> Result<Option<Signature>, ValidationError> {
    let tensors = fixture
        .import()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let layout_of = |index: usize| -> Result<(Layout, bool), ValidationError> {
        let tensor = &tensors[index];
        let wide = tensor.dtype().identity() == F64_DTYPE.identity();
        Ok((tensor.layout().clone(), wide))
    };

    let packed = |shape: &[usize], wide: bool| -> Result<(Layout, bool), ValidationError> {
        let layout = Layout::from_shape(shape, if wide { 8 } else { 4 })
            .map_err(|error| ValidationError::setup(error.to_string()))?;
        Ok((layout, wide))
    };

    let promoted = |index: usize| -> Result<(Layout, bool), ValidationError> {
        let (layout, wide) = layout_of(index)?;
        if wide {
            Ok((layout, true))
        } else {
            packed(layout.shape(), true)
        }
    };

    Ok(Some(match family {
        "add_f64" | "sub_f64" | "mul_f64" | "div_f64" | "pow_f64" | "atan2_f64"
        | "logaddexp_f64" | "maximum_f64" | "minimum_f64" => {
            let (left, right) = (promoted(0)?, promoted(1)?);
            let out = broadcast(&[left.0.shape(), right.0.shape()]);
            Signature {
                inputs: vec![left, right],
                output: packed(&out, true)?,
            }
        }
        "square_f64" | "abs_f64" | "neg_f64" | "sign_f64" | "exp_f64" | "exp2_f64"
        | "expm1_f64" | "log_f64" | "log2_f64" | "log10_f64" | "log1p_f64" | "sqrt_f64"
        | "rsqrt_f64" | "reciprocal_f64" | "sin_f64" | "cos_f64" | "tan_f64" | "asin_f64"
        | "acos_f64" | "atan_f64" | "sinh_f64" | "cosh_f64" | "tanh_f64" | "asinh_f64"
        | "acosh_f64" | "atanh_f64" | "erf_f64" | "erfc_f64" | "sigmoid_f64" | "silu_f64"
        | "relu_f64" | "gelu_f64" | "leaky_relu_f64" | "clamp_f64" | "pow_scalar_f64"
        | "cast_f32_to_f64" => {
            let input = layout_of(0)?;
            let out = input.0.shape().to_vec();
            Signature {
                inputs: vec![input],
                output: packed(&out, true)?,
            }
        }
        "sum_f64" => Signature {
            inputs: vec![layout_of(0)?],
            output: packed(&[], true)?,
        },
        "matmul_f64" | "bmm_f64" => {
            let (left, right) = (layout_of(0)?, layout_of(1)?);
            let out = matmul_shape(left.0.shape(), right.0.shape());
            Signature {
                inputs: vec![left, right],
                output: packed(&out, true)?,
            }
        }
        "linear_f64" => {
            let inputs = (0..tensors.len())
                .map(layout_of)
                .collect::<Result<Vec<_>, _>>()?;
            let mut out = inputs[0].0.shape()[..inputs[0].0.rank() - 1].to_vec();

            if inputs[1].0.rank() == 2 {
                out.push(inputs[1].0.shape()[0]);
            }

            Signature {
                inputs,
                output: packed(&out, true)?,
            }
        }
        "cast_f64_to_f32" => {
            let input = layout_of(0)?;
            let out = input.0.shape().to_vec();
            Signature {
                inputs: vec![input],
                output: packed(&out, false)?,
            }
        }
        _ => return Ok(None),
    }))
}

#[allow(clippy::too_many_arguments)]
fn names_of<K>(
    kernel: &K,
    attributes: &K::Attributes,
    signature: &Signature,
    limit: u32,
) -> Vec<(String, u32)>
where
    K: Kernel,
{
    let specs: Vec<TensorSpec<&Layout>> = signature
        .inputs
        .iter()
        .map(|(layout, wide)| spec(layout, *wide))
        .collect();
    let outputs = [spec(&signature.output.0, signature.output.1)];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &specs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    listed_schedules(kernel, attributes, query, keeps_concrete_schedules)
}

/// The four ISA kernels of one operation, in the order of [`isa_of`]: scalar, SSE, AVX2, AVX-512.
struct Isas<Scalar, Sse, Avx2, Avx512>(Scalar, Sse, Avx2, Avx512);

impl<Scalar, Sse, Avx2, Avx512> Isas<Scalar, Sse, Avx2, Avx512>
where
    Scalar: Kernel,
    Sse: Kernel<Attributes = Scalar::Attributes>,
    Avx2: Kernel<Attributes = Scalar::Attributes>,
    Avx512: Kernel<Attributes = Scalar::Attributes>,
{
    /// The schedules of the kernel that `path` names.
    #[allow(clippy::too_many_arguments)]
    fn names(
        &self,
        path: &str,
        attributes: &Scalar::Attributes,
        signature: &Signature,
        limit: u32,
    ) -> Vec<(String, u32)> {
        match isa_of(path) {
            0 => names_of(&self.0, attributes, signature, limit),
            1 => names_of(&self.1, attributes, signature, limit),
            2 => names_of(&self.2, attributes, signature, limit),
            _ => names_of(&self.3, attributes, signature, limit),
        }
    }

    /// As [`Self::names`] for a kernel set whose attributes arrive as the case's bytes (`gelu`
    /// approximation, `leaky_relu` slope, `clamp` bounds).
    #[allow(clippy::too_many_arguments)]
    fn names_decoded(
        &self,
        path: &str,
        bytes: &[u8],
        signature: &Signature,
        limit: u32,
    ) -> Vec<(String, u32)>
    where
        Scalar::Attributes: CandidateAttributes,
    {
        match Scalar::Attributes::decode(bytes) {
            Err(_) => Vec::new(),
            Ok(attributes) => self.names(path, &attributes, signature, limit),
        }
    }
}

/// The F32 call of a rank-zero F64 scalar against a dimensioned F32 operand: the scalar is
/// narrowed to F32 first, so the F32 kernel of the base operation serves the call.
fn narrowed_signature(fixture: &Fixture) -> Result<Signature, ValidationError> {
    let tensors = fixture
        .import()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let packed = |shape: &[usize]| {
        Layout::from_shape(shape, 4).map_err(|error| ValidationError::setup(error.to_string()))
    };
    let shapes: Vec<&[usize]> = tensors.iter().map(train_station::Tensor::shape).collect();

    let inputs = tensors
        .iter()
        .map(|tensor| {
            if tensor.shape().is_empty() {
                Ok((packed(&[])?, false))
            } else {
                Ok((tensor.layout().clone(), false))
            }
        })
        .collect::<Result<Vec<_>, ValidationError>>()?;

    Ok(Signature {
        inputs,
        output: (packed(&broadcast(&shapes))?, false),
    })
}

/// Every force configuration of the F64 family for this fixture: each registered kernel, and
/// each schedule it lists at 1, 2 and 4 workers when the host can run it. A rank-zero F64 scalar
/// against a dimensioned F32 operand runs the F32 kernels of the base operation.
#[allow(clippy::too_many_arguments)]
pub(in crate::correctness) fn force_configs(
    family: &str,
    fixture: &Fixture,
    attributes: &[u8],
    max_workers: u32,
) -> Result<Vec<ForceConfig>, ValidationError> {
    if family == "copy_f64" {
        return copy::force_configs(fixture, max_workers);
    }
    if matches!(
        family,
        "var_f64"
            | "std_f64"
            | "norm_f64"
            | "logsumexp_f64"
            | "softmax_f64"
            | "log_softmax_f64"
            | "layer_norm_f64"
            | "rms_norm_f64"
            | "cross_entropy_f64"
    ) {
        return crate::correctness::oracle::enumerate_force_configs_with(
            family.strip_suffix("_f64").expect("reduction suffix"),
            max_workers,
            fixture,
            attributes,
        );
    }
    if family == "scaled_dot_product_attention_f64" {
        return crate::correctness::oracle::enumerate_force_configs_with(
            family,
            max_workers,
            fixture,
            attributes,
        );
    }

    let limit = max_workers.clamp(1, 4);
    let narrowed = super::narrows_scalar(fixture);

    let (signature, paths) = if narrowed {
        let base = family.strip_suffix("_f64").unwrap_or(family);
        (
            Some(narrowed_signature(fixture)?),
            registered_kernel_paths(base)?,
        )
    } else {
        (
            signature(family, fixture)?,
            registered_kernel_paths(family)?,
        )
    };

    let mut configs = Vec::new();
    for path in paths {
        let available = host_has_feature(path.feature.as_deref());
        configs.push(ForceConfig::path(&path.name, &path.version, available));

        if !available {
            continue;
        }
        let Some(signature) = &signature else {
            continue;
        };

        let schedules = if narrowed {
            f32_schedules(family, &path.name, signature, limit)
        } else {
            schedules(family, &path.name, (signature, attributes), limit)
        };

        configs.extend(
            schedules
                .into_iter()
                .map(|schedule| ForceConfig::scheduled(&path.name, &path.version, schedule)),
        );
    }

    Ok(configs)
}
