//! Out-of-place broadcast mul. Matches `torch.mul` / `mul.Tensor`.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to_mul,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_device_binary;
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::original_scalar;
use crate::ops::shared::predicate::{NUMERIC_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

pub(crate) use kernels::cpu::MulBody;

/// Out-of-place broadcast mul (`torch.mul`).
///
/// Integer operands wrap modulo 2^bits of their dtype, identically in debug and release, and
/// never pass through a float; integer results carry no gradient edge. Two Bool operands give
/// Bool (the logical and, as in PyTorch).
///
/// A half times a single-element second operand of another real dtype (an integer, Bool, `F32`,
/// `F64` or the other half) multiplies by the F32 value of that operand's original, never by its
/// rounding to the half, and rounds the product once, as ATen's half kernel does.
///
/// The forward value of a single-element non-half **first** operand times a half keeps the
/// converted first operand, but the half operand's gradient multiplies the incoming gradient by
/// that first operand's original value (ATen's `grad * self`).
///
/// NaNs propagate from the first NaN input in logical left/right order, preserving
/// sign/payload and setting the quiet bit. Zero times infinity yields `0xffc00000` (F64
/// `0xfff8000000000000`). The bits do not depend on ISA, layout, tiling or worker count.
///
/// Applied through [`Tensor::mul`] and [`Tensor::mul_`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Mul;

pub use kernels::cpu::{MulCpuAvx2Kernel, MulCpuAvx512Kernel, MulCpuScalarKernel, MulCpuSseKernel};
pub use kernels::f64::{
    MulF64CpuAvx2Kernel, MulF64CpuAvx512Kernel, MulF64CpuScalarKernel, MulF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_mul_int;
pub use kernels::int::{MulIntCpuAvx2Kernel, MulIntCpuPortableKernel};

pub(super) const MUL: OperationIdentity = OperationIdentity {
    name: "mul",
    version: "1.0.0",
};

impl Operation for Mul {
    const PROMOTION: Promotion = Promotion::Pairwise;
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_device_binary("mul", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Mul {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: mul_save,
        vjp: mul_requested,
    });

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        request.map(|ordinal| {
            let factor = request.tensor(crate::SavedOrigin::input(1 - ordinal))?;
            let part = gy.mul(&crate::gradtrack::higher::conjugate(&factor)?)?;
            let reduced = crate::gradtrack::higher::sum_to(&part, request.input_shape(ordinal)?)?;

            // Only the operand's dtype is needed, and its save may be metadata-only.
            let operand = request
                .saved(crate::SavedOrigin::input(ordinal))
                .ok_or_else(|| {
                    TensorError::new(
                        ErrorKind::Gradient,
                        "higher-order input metadata is missing",
                    )
                })?;
            original_scalar::in_operand_dtype(reduced, operand.dtype())
        })
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "mul cotangent is missing"))?;
        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;

        if original_scalar::is_pair(saved[0].dtype(), saved[1].dtype()) {
            return Ok(vec![
                original_scalar::reduce(&gy.mul(&right)?, left.shape(), saved[0].dtype())?,
                original_scalar::reduce(&gy.mul(&left)?, right.shape(), saved[1].dtype())?,
            ]);
        }

        Ok(vec![
            sum_to_mul(gy, &right, left.shape())?,
            sum_to_mul(gy, &left, right.shape())?,
        ])
    }
}

fn mul_save(_attributes: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }

    let ordinal = origin.ordinal();
    let other = if ordinal == 0 { 1 } else { 0 };

    if demand.contains(other) {
        SaveKind::Tensor
    } else if demand.contains(ordinal) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn mul_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "mul cotangent is missing"))?;
    let left = request.saved(SavedOrigin::input(0));
    let right = request.saved(SavedOrigin::input(1));
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let (input, factor) = if ordinal == 0 {
            (left, right)
        } else {
            (right, left)
        };

        let factor =
            factor.ok_or_else(|| TensorError::new(ErrorKind::Gradient, "mul factor is missing"))?;
        let input = input
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "mul input layout is missing"))?;
        let shape = input.layout().shape();
        let gradient = if original_scalar::is_pair(input.dtype(), factor.dtype()) {
            original_scalar::reduce(&gy.mul(&factor.tensor()?)?, shape, input.dtype())?
        } else {
            sum_to_mul(gy, &factor.tensor()?, shape)?
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

pub(crate) fn install_mul(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Mul>(OperationSpec {
        identity: MUL,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::Any,
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    crate::ops::shared::complex::install::<2>(builder, MUL, "mul_complex_cpu")?;
    crate::ops::add::scalar_rhs::install::<2>(builder)?;

    builder.register_differentiation::<Mul>()
}

impl Tensor {
    /// Out-of-place broadcast mul (`torch.mul`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operands do not broadcast; [`ErrorKind::Dtype`] if the dtype
    /// pair is not supported or cannot be promoted; [`ErrorKind::Device`] if the operands are on
    /// different devices or on a device the operation does not support.
    pub fn mul(&self, other: &Tensor) -> Result<Self, TensorError> {
        if original_scalar::applies(self, other)
            && let Some(product) = original_scalar::evaluate::<Mul>(self, other, Tensor::mul)?
        {
            return Ok(product);
        }

        // Only a tracked call differs: its derivative reads this operand's original value.
        if (self.track().is_some() || other.track().is_some())
            && original_scalar::applies(other, self)
            && let Some(product) =
                original_scalar::evaluate_leading::<Mul>(self, other, Tensor::mul)?
        {
            return Ok(product);
        }

        self.apply_inputs(Mul, &[other])
    }

    /// In-place [`Tensor::mul`]: writes the result into `self`.
    ///
    /// A wider real float result rounds once into `self`'s dtype, a wider integer result wraps into
    /// an integer `self`, and a complex result is refused for a real `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::mul`], plus [`ErrorKind::Shape`] if the result would expand `self`,
    /// [`ErrorKind::Dtype`] if the result cannot be cast to `self`'s dtype, and
    /// [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is on. A
    /// failed call leaves `self` unchanged.
    pub fn mul_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.check_inplace_cast_dtype("mul_", other)?;
        crate::gradtrack::pilot(self)?;

        let result = self.mul(other)?;
        let result = self.cast_inplace_result(result)?;
        self.commit_snapshot("mul_", result)
    }
}

binary_operators!(Mul::mul, MulAssign::mul_assign, mul, mul_);

crate::ops::add::scalar_rhs::scalar_methods!(
    2,
    mul_scalar,
    mul_scalar_,
    mul_scalar_complex,
    mul_scalar_complex_,
    mul_scalar_complex128,
    mul_scalar_complex128_,
    "mul",
    "",
    ""
);

mod kernels;
#[cfg(test)]
mod tests;
