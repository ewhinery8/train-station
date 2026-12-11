//! Truncating-quotient `fmod`. Sign of the dividend; a float `/0` is NaN, an integer `/0` is Execution.

use crate::dtype::{
    BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, HALF_FLOAT_INTEGER_DTYPES,
};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue, sum_to};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelConfiguration, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
    partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_broadcast;
use crate::ops::shared::cpu::elementwise_configs;
use crate::ops::shared::drivers::run::PrioritySlot;
use crate::ops::shared::int::engine::OutputKind;
use crate::ops::shared::int::infer::{Operands, infer_half_float_or_integer_pair};
use crate::ops::shared::predicate::supports_binary;
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, DeviceIdentity, ProviderIdentity, RuntimeBuilder,
};
use crate::tensor::Tensor;

mod backward;
mod kernels;
mod original_divisor;
mod quotient;
#[cfg(test)]
mod tests;

/// Out-of-place broadcast `fmod` with truncating-quotient semantics (`torch.fmod`): the result
/// has the sign of the dividend. It is not `torch.remainder`, whose result has the sign of the
/// divisor.
///
/// Runs on F32, F64, F16, BF16 and the ten integer dtypes (not Bool). A mixed pair promotes to the
/// dtype of PyTorch's `result_type`: mixed integer dtypes through the catalog table, and an
/// integer with a float or F32 with F64 in the float dtype (the integer rounded to it). A half
/// with a rank-zero operand of any real dtype, or an integer or Bool with a half, stays that half;
/// at the same rank a half with F32 promotes to F32, a half with F64 to F64, and F16 with BF16 to
/// F32.
///
/// A float zero divisor (including `-0`) is not an error: `fmod(x, 0)` is NaN, as in PyTorch.
/// For integers the result is the same truncating `fmod`, a signed `MIN % -1` is 0, and a zero
/// divisor is [`ErrorKind::Execution`] at its lowest logical position (PyTorch raises
/// `ZeroDivisionError`); a failed evaluation publishes no output. This is why the operation is
/// [`FailureBehavior::ContentFallible`].
///
/// Integers carry no gradient. For floats `d/da = 1` and `d/db = -trunc(a/b)`, and each gradient
/// has its operand's dtype. The derivative is piecewise: at a quotient jump the LibTorch formula
/// is used.
///
/// Applied through [`Tensor::fmod`] and [`Tensor::fmod_`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Fmod;

pub use kernels::f64::FmodF64CpuScalarKernel;
pub use kernels::int::FmodIntCpuPortableKernel;
pub(crate) use kernels::int::install_int_kernels as install_fmod_int;
pub use kernels::simd::{FmodCpuAvx2Kernel, FmodCpuAvx512Kernel, FmodCpuSseKernel};
pub use kernels::simd_f64::{FmodF64CpuAvx2Kernel, FmodF64CpuAvx512Kernel, FmodF64CpuSseKernel};

/// CPU scalar kernel for [`Fmod`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodCpuScalarKernel;

const FMOD: OperationIdentity = OperationIdentity {
    name: "fmod",
    version: "1.0.0",
};

const CPU_DEVICES: &[DeviceIdentity] = &[CPU_DEVICE];

impl Operation for Fmod {
    const PROMOTION: Promotion = Promotion::Pairwise;
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "fmod requires two inputs",
            ));
        };
        if left.dtype != F32_DTYPE.identity() || right.dtype != F32_DTYPE.identity() {
            return infer_half_float_or_integer_pair(
                "fmod",
                inputs,
                (Operands::Pair, OutputKind::Input),
            );
        }
        if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "fmod requires cpu"));
        }

        let layout = infer_broadcast(left.shape(), right.shape(), F32_DTYPE.element_stride())?;

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Fmod {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(2);

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "fmod cotangent is missing"))?;

        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;
        let _saved_fmod = saved[2].tensor()?;
        let left_view = left.expand(gy.shape())?;
        let right_view = right.expand(gy.shape())?;

        let divisor_grad = if left.dtype().identity() == F16_DTYPE.identity()
            || left.dtype().identity() == BF16_DTYPE.identity()
        {
            // The quotient comes from the saved operands, not their expansions: the half
            // `div_trunc` picks its rounding class from the divisor's own layout, as ATen's
            // `self.div(other, "trunc")` does.
            backward::cotangent_half::divisor_cotangent_half(gy, &left, &right)?
        } else if gy.dtype().identity() == F64_DTYPE.identity() {
            backward::cotangent_f64::divisor_cotangent_f64(gy, &left_view, &right_view)?
        } else {
            quotient::divisor_cotangent(gy, &left_view, &right_view)?
        };
        let divisor_grad = sum_to(&divisor_grad, right.shape())?;

        Ok(vec![
            sum_to(gy, left.shape())?,
            // A half call recorded over its original divisor returns that divisor's dtype.
            if divisor_grad.dtype().identity() == right.dtype().identity() {
                divisor_grad
            } else {
                divisor_grad.cast(right.dtype())?
            },
        ])
    }
}

// SAFETY: F32 CPU only; supports admits matching broadcast signatures; fresh
// outputs are fully initialized; empty layouts neither read nor write.
unsafe impl Kernel for FmodCpuScalarKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        // One dtype dispatch on the first input: selection asks every F32-family kernel about
        // each F64 and integer call too, which must pay one test rather than three failed
        // eligibility scans.
        let Some(first) = signature.inputs.first() else {
            return false;
        };

        if first.dtype == F32_DTYPE.identity() {
            supports_binary::<f32>(signature)
        } else if first.dtype == F16_DTYPE.identity() {
            supports_binary::<F16>(signature)
        } else if first.dtype == BF16_DTYPE.identity() {
            supports_binary::<Bf16>(signature)
        } else {
            false
        }
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        if crate::ops::shared::cpu::packed_elementwise(
            signature.inputs[0].layout,
            signature.inputs[1].layout,
            signature.outputs[0].layout,
        ) {
            elementwise_configs(query, IsaLane::Scalar)
        } else {
            crate::ops::shared::cpu::direct_serial(query, IsaLane::Scalar)
        }
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_fmod_scalar(&mut call)
    }
}

fn run_fmod_scalar(call: &mut KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
    if kernels::half::is_half(call) {
        kernels::half::run(call)?;
        return Ok(KernelOutcome::Ready);
    }

    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let packed = crate::ops::shared::cpu::packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;

    if packed && workers > 1 {
        let numel = call.outputs()[0].spec().layout.numel();
        let span = crate::ops::shared::simd::PackedF32Range::from_inputs(
            [left, right],
            &mut call.outputs()[0],
            (0, numel),
        );

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }

            let part = partition_contiguous(numel, rank, workers);
            let mut span = span;
            span.start = part.0;
            span.end = part.1;

            // SAFETY: the partition covers initialized F32 bytes and exclusive output bytes; view
            // offsets may be unaligned and no alignment is assumed.
            unsafe { kernels::simd::fmod_span(span) };
        })?;

        return Ok(KernelOutcome::Ready);
    }

    kernels::cpu::fmod_cpu::<f32>(left, right, &mut call.outputs()[0]);
    Ok(KernelOutcome::Ready)
}

pub(crate) fn install_fmod(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Fmod>(OperationSpec {
        identity: FMOD,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(HALF_FLOAT_INTEGER_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: FMOD,
            identity: KernelIdentity {
                name: "fmod_cpu_scalar",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        FmodCpuScalarKernel,
    )?;

    builder.register_kernel(
        KernelSpec {
            operation: FMOD,
            identity: KernelIdentity {
                name: "fmod_f64_cpu_scalar",
                version: "1.0.0",
            },
            priority: PrioritySlot::F64.priority(None),
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        FmodF64CpuScalarKernel,
    )?;

    kernels::simd::install(builder)?;
    kernels::simd_f64::install(builder)?;
    quotient::install(builder)?;
    crate::ops::add::scalar_rhs::install::<5>(builder)?;

    builder.register_differentiation::<Fmod>()
}

impl Tensor {
    /// Out-of-place broadcast `fmod` (`torch.fmod`): truncating quotient, so the result has the
    /// sign of the dividend.
    ///
    /// A float zero divisor (including `-0`) gives NaN; an integer zero divisor is an error. See
    /// [`Fmod`](crate::Fmod) for dtype promotion.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtype
    /// pair is not supported or cannot be promoted; [`ErrorKind::Device`] if the operands are on
    /// different devices or on a device the operation does not support. Shape errors are reported
    /// before dtype errors. An integer zero divisor is an [`ErrorKind::Execution`] error at
    /// evaluation.
    pub fn fmod(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_divisor::applies(self, other) {
            return original_divisor::fmod(self, other);
        }

        self.apply_inputs(Fmod, &[other])
            .map_err(|error| self.shape_before_dtype("fmod", (other, error)))
    }

    /// In-place [`Tensor::fmod`]: writes the result into `self`.
    ///
    /// The remainder is computed in the promoted dtype and converts once into `self`'s dtype. A
    /// real float `self` accepts any real float, integer or Bool operand; an integer `self` accepts
    /// an integer or Bool operand whose promoted dtype is an integer (the conversion never changes
    /// a value, because a truncated remainder is bounded by the dividend). A float or complex
    /// operand into an integer `self`, and a Bool or complex `self`, are refused.
    ///
    /// # Errors
    ///
    /// As [`Tensor::fmod`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result cannot be cast to `self`'s dtype, and
    /// [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is on.
    /// Shape errors are reported before dtype errors. A failed call leaves `self` unchanged.
    pub fn fmod_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();

        if caps.boolean {
            // No Bool or complex truncating-remainder kernel exists: every source is refused
            // after the shape check, as ATen reports its operation-domain error after the
            // broadcast and, for a tracked complex leaf, after the leaf-mutation check.
            return self.refuse_inplace_float_quotient("fmod_", other);
        }

        if caps.complex {
            crate::gradtrack::pilot(self)?;
            return self.refuse_inplace_float_quotient("fmod_", other);
        }

        let casts_result = caps.real_float || caps.integer;
        if casts_result {
            self.check_inplace_cast_dtype("fmod_", other)?;
        } else {
            self.check_inplace_dtype("fmod_", other)?;
        }

        if caps.integer {
            self.check_inplace_extent("fmod_", other)?;
        }

        crate::gradtrack::pilot(self)?;
        let result = self.fmod(other)?;
        let result = if casts_result {
            self.cast_inplace_result(result)?
        } else {
            result
        };

        self.commit_snapshot("fmod_", result)
    }
}

crate::ops::add::scalar_rhs::scalar_methods!(
    5,
    fmod_scalar,
    fmod_scalar_,
    fmod_scalar_complex,
    fmod_scalar_complex_,
    fmod_scalar_complex128,
    fmod_scalar_complex128_,
    "fmod",
    "",
    " An integer zero divisor is an [`ErrorKind::Execution`](crate::ErrorKind::Execution) error at evaluation."
);
