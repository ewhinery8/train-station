//! Out-of-place linear projection. Matches `torch.nn.functional.linear`, not `matmul`.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, matmul_candidates, serial_direct,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::linear::shape::{
    BiasKind, bias_kind, infer_layout, linear_dims, linear_inputs, linear_jobs,
    linear_output_equals, linear_shape, require_cpu,
};
use crate::ops::matmul::{
    ContractionExtent, Facts, MATMUL_DTYPES, Projection, contraction_spec,
    integer_contraction_dtype,
};
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::half_reduce::is_half;
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

mod backward;
mod broadcast;
mod kernels;
mod shape;
#[cfg(test)]
mod tests;

/// Linear projection `Y = X Wᵀ + b` with the weight stored output-by-input
/// (`torch.nn.functional.linear`).
///
/// `X[...,K]` and weight `[N,K]` yield `[...,N]`. Weight `[K]` yields `[...]` (a rank-1 input
/// yields a scalar `[]`). The bias broadcasts to the output, subject to ATen's fused matrix rules
/// for contiguous operands. Batched weights are not supported.
///
/// Applied through [`Tensor::linear`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Linear {
    weight_vector: bool,
    bias: bool,
    bias_scalar: bool,
}

/// CPU scalar kernel for [`Linear`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LinearCpuScalarKernel;

pub use kernels::cpu::{LinearCpuAvx2Kernel, LinearCpuAvx512Kernel, LinearCpuSseKernel};

const LINEAR: OperationIdentity = OperationIdentity {
    name: "linear",
    version: "1.0.0",
};

const KERNEL_VERSION: &str = "1.0.0";

impl Linear {
    /// Builds the operation from the weight rank (`weight_vector`) and the bias form: `None` for
    /// no bias, `Some(true)` for a scalar bias, `Some(false)` for a vector bias.
    #[inline]
    pub const fn new(weight_vector: bool, bias: Option<bool>) -> Self {
        Self {
            weight_vector,
            bias: bias.is_some(),
            bias_scalar: matches!(bias, Some(true)),
        }
    }

    /// Whether the weight is rank 1, so the output drops the feature axis.
    #[inline]
    pub const fn weight_vector(&self) -> bool {
        self.weight_vector
    }

    /// Whether a bias operand is present.
    #[inline]
    pub const fn bias(&self) -> bool {
        self.bias
    }

    /// Whether the bias operand is a scalar.
    #[inline]
    pub const fn bias_scalar(&self) -> bool {
        self.bias_scalar
    }
}

impl Operation for Linear {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Linear;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        self
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let (input, weight, bias) = linear_inputs(inputs)?;

        let dtype = if let Some(dtype) = crate::ops::shared::complex::dtype(input.dtype) {
            dtype
        } else if let Some(dtype) = integer_contraction_dtype(input.dtype) {
            dtype
        } else {
            real_float_dtype(input.dtype).ok_or_else(|| {
                TensorError::new(ErrorKind::Dtype, "linear requires a real floating dtype")
            })?
        };

        if inputs.iter().any(|spec| spec.dtype != input.dtype) {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "linear requires operands of one dtype",
            ));
        }
        require_cpu(input)?;
        require_cpu(weight)?;
        if let Some(bias) = bias {
            require_cpu(bias)?;
        }

        let dims = linear_dims(input.shape(), weight.shape())?;
        let layout = infer_layout(input.shape(), dims, dtype.element_stride())?;
        let kind = bias_kind(bias, input.layout, &layout)?;

        if attributes.weight_vector != dims.weight_vector
            || attributes.bias != kind.is_some()
            || attributes.bias_scalar != matches!(kind, Some(BiasKind::Scalar))
        {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "linear attributes do not match the operands",
            ));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([
            u8::from(attributes.weight_vector),
            u8::from(attributes.bias),
            u8::from(attributes.bias_scalar),
        ]))
    }
}

// SAFETY: real float CPU only; supports admits signatures infer produces, including
// empty batch and empty K; dest is fully initialized; empty outputs write nothing.
unsafe impl Kernel for LinearCpuScalarKernel {
    type Attributes = Linear;

    fn supports(&self, attributes: &Linear, signature: KernelSignature<'_>) -> bool {
        linear_signature(attributes, signature)
    }

    fn configurations(
        &self,
        _attributes: &Linear,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        linear_configs(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        _attributes: &Linear,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_real(crate::ops::shared::simd::Isa::Sse, &mut call)?;
        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install_linear(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Linear>(OperationSpec {
        identity: LINEAR,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(MATMUL_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    builder.register_kernel(
        KernelSpec {
            operation: LINEAR,
            identity: KernelIdentity {
                name: "linear_cpu_scalar",
                version: KERNEL_VERSION,
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        LinearCpuScalarKernel,
    )?;
    kernels::cpu::install(builder)?;
    kernels::int::install(builder)?;
    kernels::complex::install(builder)?;
    builder.register_differentiation::<Linear>()
}

impl Tensor {
    /// Linear projection `self * weightᵀ + bias` (`torch.nn.functional.linear`).
    ///
    /// Weight is `[N,K]` or `[K]`. The bias broadcasts to the output. A rank-2 input with a bias
    /// requires a matrix weight. A contiguous input with a contiguous vector-like bias uses
    /// ATen's flattened-matrix broadcast rules.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operand shapes are incompatible, [`ErrorKind::Dtype`] for an
    /// unsupported or mismatched dtype and [`ErrorKind::Device`] for a device mismatch.
    pub fn linear(&self, weight: &Tensor, bias: Option<&Tensor>) -> Result<Self, TensorError> {
        let scalar = bias.is_some_and(|bias| bias.rank() == 0);
        let attributes = Linear::new(weight.rank() == 1, bias.map(|_| scalar));
        match bias {
            Some(bias) => self.apply_inputs(attributes, &[weight, bias]),
            None => self.apply_inputs(attributes, &[weight]),
        }
    }
}

fn linear_signature(attributes: &Linear, signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let Some(dtype) = inputs.first().and_then(|spec| real_float_dtype(spec.dtype)) else {
        return false;
    };
    let expected = 2 + usize::from(attributes.bias);
    inputs.len() == expected
        && outputs.len() == 1
        && inputs.iter().chain(outputs.iter()).all(|spec| {
            spec.dtype == dtype.identity()
                && spec.device == CPU_DEVICE
                && spec.layout.element_stride() == dtype.element_stride()
        })
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && attributes.weight_vector == (inputs[1].rank() == 1)
        && attributes.bias == (inputs.len() == 3)
        && attributes.bias_scalar == inputs.get(2).is_some_and(|bias| bias.rank() == 0)
        && linear_output_equals(inputs, outputs[0].shape())
}

pub(super) fn linear_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();

    if !shape::simple_bias(signature.inputs) {
        return serial_direct(query, isa);
    }

    let (jobs, shape) = if signature.inputs.len() >= 2 && signature.outputs.len() == 1 {
        let input = signature.inputs[0].layout;
        let weight = signature.inputs[1].layout;
        let out = signature.outputs[0].layout;
        (linear_jobs(input, out), linear_shape(input, weight, out))
    } else {
        (0, (1, 0, 0, 0))
    };

    if signature
        .inputs
        .first()
        .is_some_and(|input| is_half(input.dtype))
    {
        return crate::ops::matmul::half_contraction_configs(query, isa, shape);
    }

    // The schedule is fitted to the product that runs (`Projection`).
    let dtype_bytes = signature
        .outputs
        .first()
        .map_or(4, |output| output.layout.element_stride() as u16);
    let facts = projection_facts(signature.inputs, shape, (dtype_bytes, isa));
    // Only the F32 and F64 kernels choose a product; complex elements keep their rows.
    let real = signature
        .inputs
        .first()
        .is_some_and(|input| matches!(input.dtype.name, "f32" | "f64"));
    let projection = if real {
        Projection::of(&facts)
    } else {
        Projection::Rows
    };
    let extent = ContractionExtent {
        dtype_bytes,
        jobs: match projection {
            Projection::Rows => jobs,
            Projection::Vector | Projection::Transposed => facts.columns,
        },
        shape: projection.extents(shape.0, &facts),
        feed: projection.feed(&facts),
    };

    // A transposed product also holds its scratch matrix; the memory gates read it here.
    matmul_candidates(contraction_spec(query, isa, extent))
        .holding(projection.scratch_bytes(&facts) as u64)
}

/// What decides the product of a real call (`crate::ops::matmul::Projection`), read from
/// its signature as the kernel reads it from the call's geometry.
fn projection_facts(
    inputs: &[TensorSpec<&Layout>],
    shape: (usize, usize, usize, usize),
    (dtype_bytes, isa): (u16, IsaLane),
) -> Facts {
    let (batch, rows, columns, k) = shape;
    let last = |layout: &Layout| layout.byte_strides().last().copied().unwrap_or(0);
    let weight = inputs.get(1).map(|weight| weight.layout);

    Facts {
        one: batch == 1,
        rows,
        columns,
        k,
        element: dtype_bytes as isize,
        input_term: inputs.first().map_or(0, |input| last(input.layout)),
        weight: match weight {
            Some(weight) if weight.rank() == 2 => {
                (weight.byte_strides()[0], weight.byte_strides()[1])
            }
            Some(weight) => (0, last(weight)),
            None => (0, 0),
        },
        // One feature reads one bias element, as does a bias of rank zero.
        bias: inputs.get(2).map(|bias| {
            if columns == 1 {
                0
            } else {
                bias.layout.byte_strides().first().copied().unwrap_or(0)
            }
        }),
        whole: isa == IsaLane::Avx2,
    }
}

fn run_real(
    isa: crate::ops::shared::simd::Isa,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    if broadcast::needed(call) {
        broadcast::run_real(call);
        Ok(())
    } else {
        crate::ops::matmul::run_linear_packed(isa, call)
    }
}
