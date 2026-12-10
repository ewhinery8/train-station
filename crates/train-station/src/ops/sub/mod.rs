//! Out-of-place broadcast sub. Matches `torch.sub` / `sub.Tensor` with alpha 1.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to,
    sum_to_neg,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_difference;
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

pub(crate) use kernels::cpu::SubBody;

/// Out-of-place broadcast sub. Matches `torch.sub` / `sub.Tensor` with alpha 1.
///
/// Integer operands wrap modulo 2^bits of their dtype, identically in debug and release, and
/// never pass through a float; integer results carry no gradient edge. Two Bool operands are
/// a [`crate::ErrorKind::Dtype`] error, as in PyTorch (`bitwise_xor` is the Bool difference).
///
/// In-place [`Tensor::sub_`] is snapshot rebind, not storage mutation. Not
/// `sub.Scalar`. Complex inputs evaluate `self + (-1 + 0i) * other`, including
/// alpha's zero terms. The right VJP sign-negates each seed component.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Sub;

pub use kernels::cpu::{SubCpuAvx2Kernel, SubCpuAvx512Kernel, SubCpuScalarKernel, SubCpuSseKernel};
pub use kernels::f64::{
    SubF64CpuAvx2Kernel, SubF64CpuAvx512Kernel, SubF64CpuScalarKernel, SubF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_sub_int;
pub use kernels::int::{SubIntCpuAvx2Kernel, SubIntCpuPortableKernel};

pub(super) const SUB: OperationIdentity = OperationIdentity {
    name: "sub",
    version: "1.0.0",
};

impl Operation for Sub {
    const PROMOTION: Promotion = Promotion::PairwiseDifference;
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
        infer_difference("sub", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Sub {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: sub_save,
        vjp: sub_requested,
    });

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        request.map(|ordinal| {
            let part = if ordinal == 0 {
                gy.clone()
            } else {
                crate::gradtrack::higher::negate(gy)?
            };
            crate::gradtrack::higher::sum_to(&part, request.input_shape(ordinal)?)
        })
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "sub cotangent is missing"))?;

        Ok(vec![
            sum_to(gy, saved[0].layout().shape())?,
            sum_to_neg(gy, saved[1].layout().shape())?,
        ])
    }
}

fn sub_save(_attributes: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn sub_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "sub cotangent is missing"))?;

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let saved = request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "sub input layout is missing"))?;

        let gradient = if ordinal == 0 {
            sum_to(gy, saved.layout().shape())?
        } else {
            sum_to_neg(gy, saved.layout().shape())?
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

pub(crate) fn install_sub(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Sub>(OperationSpec {
        identity: SUB,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    crate::ops::shared::complex::install::<1>(builder, SUB, "sub_complex_cpu")?;
    crate::ops::add::scalar_rhs::install::<1>(builder)?;
    builder.register_differentiation::<Sub>()
}

impl Tensor {
    /// Out-of-place broadcast sub (`torch.sub` / `sub.Tensor`, alpha 1).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn sub(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Sub, &[other])
    }

    /// Snapshot in-place sub. `other` may broadcast; this handle never expands. The result keeps
    /// this handle's dtype: a wider real float computes wide and rounds once into it, as ATen's
    /// `canCast` allows, a wider integer wraps into an integer target, and a complex source is
    /// refused.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`]. A
    /// failed op leaves the previous handle unchanged.
    pub fn sub_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.check_inplace_cast_dtype("sub_", other)?;
        crate::gradtrack::pilot(self)?;

        let result = self.sub(other)?;
        let result = self.cast_inplace_result(result)?;
        self.commit_snapshot("sub_", result)
    }
}

binary_operators!(Sub::sub, SubAssign::sub_assign, sub, sub_);

crate::ops::add::scalar_rhs::scalar_methods!(
    1,
    sub_scalar,
    sub_scalar_,
    sub_scalar_complex,
    sub_scalar_complex_,
    sub_scalar_complex128,
    sub_scalar_complex128_,
    "sub"
);

mod kernels;
#[cfg(test)]
mod tests;
