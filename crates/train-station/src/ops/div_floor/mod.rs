//! Broadcast floor division of F32/F64, same-half and integer operands.

use crate::dtype::HALF_FLOAT_INTEGER_DTYPES;
use crate::error::TensorError;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::original_scalar;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod derivative;
pub(super) mod element;
pub(super) mod forward;
pub(super) mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::int::DivFloorIntCpuPortableKernel;
pub(crate) use kernels::int::install_int_kernels as install_div_floor_int;

pub use kernels::{
    DivFloorCpuAvx2Kernel, DivFloorCpuAvx512Kernel, DivFloorCpuScalarKernel, DivFloorCpuSseKernel,
    DivFloorF64CpuAvx2Kernel, DivFloorF64CpuAvx512Kernel, DivFloorF64CpuScalarKernel,
    DivFloorF64CpuSseKernel,
};

/// Out-of-place broadcast floor division (`torch.div` with `rounding_mode="floor"`) on F32, F64,
/// F16, BF16 and the ten integer dtypes.
///
/// For floats the quotient is rebuilt from the rounded remainder, as `c10::div_floor_floating`
/// does, so it is not `floor(a / b)` computed with one rounding (`6 / 0.3f32` gives 19, not 20).
/// A floating zero divisor gives the IEEE quotient, a zero quotient has the sign of `a / b`, and
/// infinite dividends and NaN operands give NaN.
///
/// A mixed pair promotes to the dtype of PyTorch's `result_type`: two different integers, an
/// integer or Bool with a float, and F32 with F64 give the wider kind; two different halves give
/// F32. Pure Bool and complex operands are refused. Integers never pass through floats. Signed
/// `MIN / -1` returns `MIN`; a zero integer divisor fails with
/// [`ErrorKind::Execution`](crate::ErrorKind::Execution) at the lowest logical index and publishes
/// no output.
///
/// The gradient with respect to each floating input is zero, and higher-order differentiation is
/// unsupported; integers have no gradients. Applied through [`Tensor::div_floor`] and
/// [`Tensor::div_floor_`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DivFloor;

const DIV_FLOOR: OperationIdentity = OperationIdentity {
    name: "div_floor",
    version: "1.0.0",
};

impl Operation for DivFloor {
    const PROMOTION: Promotion = Promotion::Pairwise;
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        crate::ops::shared::predicate::unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        crate::ops::shared::int::infer::infer_half_float_or_integer_pair(
            "div_floor",
            inputs,
            (
                crate::ops::shared::int::infer::Operands::Pair,
                crate::ops::shared::int::engine::OutputKind::Input,
            ),
        )
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(crate) fn install_div_floor(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<DivFloor>(OperationSpec {
        identity: DIV_FLOOR,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(HALF_FLOAT_INTEGER_DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::install(builder)?;
    builder.register_differentiation::<DivFloor>()
}

impl Tensor {
    /// Out-of-place broadcast floor division (`torch.div` with `rounding_mode="floor"`).
    ///
    /// See [`DivFloor`](crate::ops::DivFloor) for dtype promotion and zero-divisor behavior.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the operands do not broadcast, even when
    /// their dtype has no floor quotient (two Bools), as in ATen.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported pair.
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a device mismatch or a non-CPU
    /// operand.
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution) for different runtimes or, at
    /// evaluation, a zero integer divisor.
    pub fn div_floor(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(quotient) =
                original_scalar::evaluate::<DivFloor>(self, other, Tensor::div_floor)?
        {
            return Ok(quotient);
        }
        self.apply_inputs(DivFloor, &[other])
            .map_err(|error| self.shape_before_dtype("div_floor", (other, error)))
    }

    /// In-place [`Tensor::div_floor`]: writes the result into `self`.
    ///
    /// The quotient is computed and floored in the promoted dtype, then rounds into a real float
    /// `self` or wraps into an integer `self` (a wider integer or Bool operand included). A complex
    /// operand into a real float `self`, a float or complex operand into an integer `self`, and a
    /// Bool or complex `self` are refused.
    ///
    /// # Errors
    ///
    /// As [`Tensor::div_floor`], plus [`ErrorKind::Shape`](crate::ErrorKind::Shape) if the result
    /// would expand `self`, [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result cannot be
    /// stored in `self`'s dtype, and [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if `self`
    /// is a requires-grad leaf while gradient recording is on. Shape errors are reported before
    /// dtype errors. A failed call leaves `self` unchanged.
    pub fn div_floor_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        let caps = self.dtype().caps();
        if caps.boolean {
            return self.refuse_inplace_float_quotient("div_floor_", other);
        }
        if caps.complex {
            // The leaf-mutation check precedes ATen's operation-domain error.
            crate::gradtrack::pilot(self)?;
            return self.refuse_inplace_float_quotient("div_floor_", other);
        }
        let casts_result = caps.real_float || caps.integer;
        if casts_result {
            self.check_inplace_cast_dtype("div_floor_", other)?;
        } else {
            self.check_inplace_dtype("div_floor_", other)?;
        }
        if caps.integer {
            // An integer quotient can fail at a zero divisor, and ATen reports an expanding
            // source before it evaluates anything.
            self.check_inplace_extent("div_floor_", other)?;
        }

        crate::gradtrack::pilot(self)?;
        let result = self.div_floor(other)?;
        // A real float target rounds the floored quotient into itself and an integer target
        // wraps it.
        let result = if casts_result {
            self.cast_inplace_result(result)?
        } else {
            result
        };

        self.commit_snapshot("div_floor_", result)
    }
}
