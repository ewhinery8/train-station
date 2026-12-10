//! Out-of-place broadcast add. Matches `torch.add` / `add.Tensor` with alpha 1.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, Promotion,
    RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_device_binary;
use crate::ops::shared::operators::binary_operators;
use crate::ops::shared::predicate::{NUMERIC_DTYPES, unit_attrs};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

pub(crate) mod scalar_rhs;

/// Out-of-place broadcast add. Matches `torch.add` / `add.Tensor` with alpha 1.
///
/// Integer operands wrap modulo 2^bits of their dtype, identically in debug and release, and
/// never pass through a float; integer results carry no gradient edge. Two Bool operands give
/// Bool (the logical or, as in PyTorch).
///
/// In-place [`Tensor::add_`] is snapshot rebind, not storage mutation. Not
/// `add.Scalar` or `addmm`.
/// Real NaNs propagate from the first NaN input in logical left/right order, preserving
/// sign/payload and setting the quiet bit. Opposite real infinities yield `0xffc00000`.
/// Complex inputs evaluate `self + (1 + 0i) * other`, including alpha's zero terms.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Add;

pub(crate) use kernels::cpu::AddBody;
pub use kernels::cpu::{AddCpuAvx2Kernel, AddCpuAvx512Kernel, AddCpuScalarKernel, AddCpuSseKernel};
pub use kernels::f64::{
    AddF64CpuAvx2Kernel, AddF64CpuAvx512Kernel, AddF64CpuScalarKernel, AddF64CpuSseKernel,
};
pub(crate) use kernels::int::install_int_kernels as install_add_int;
pub use kernels::int::{AddIntCpuAvx2Kernel, AddIntCpuPortableKernel};

pub(super) const ADD: OperationIdentity = OperationIdentity {
    name: "add",
    version: "1.0.0",
};

impl Operation for Add {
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
        infer_device_binary("add", inputs)
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Add {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: add_save,
        vjp: add_requested,
    });

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        request.map(|ordinal| crate::gradtrack::higher::sum_to(gy, request.input_shape(ordinal)?))
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "add cotangent is missing"))?;

        Ok(vec![
            sum_to(gy, saved[0].layout().shape())?,
            sum_to(gy, saved[1].layout().shape())?,
        ])
    }
}

fn add_save(_attributes: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn add_requested(
    _attributes: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "add cotangent is missing"))?;

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let saved = request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "add input layout is missing"))?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: sum_to(gy, saved.layout().shape())?,
        });
    }

    Ok(gradients)
}

pub(crate) fn install_add(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Add>(OperationSpec {
        identity: ADD,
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
    crate::ops::shared::complex::install::<0>(builder, ADD, "add_complex_cpu")?;
    scalar_rhs::install::<0>(builder)?;

    builder.register_differentiation::<Add>()
}

impl Tensor {
    /// Out-of-place broadcast add (`torch.add` / `add.Tensor`, alpha 1).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`].
    pub fn add(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Add, &[other])
    }

    /// Snapshot in-place add. `other` may broadcast; this handle never expands.
    ///
    /// A view rebinds **this** handle. The base tensor still points at the old
    /// value. Underscore does not promise zero allocation. The result keeps this handle's
    /// dtype: a wider real float computes wide and rounds once into it, as ATen's `canCast`
    /// allows, a wider integer wraps into an integer target, and a complex source is refused.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`], [`ErrorKind::Device`], or [`ErrorKind::Shape`]. A
    /// failed op leaves the previous handle unchanged.
    pub fn add_(&mut self, other: &Tensor) -> Result<(), TensorError> {
        self.check_inplace_cast_dtype("add_", other)?;
        crate::gradtrack::pilot(self)?;

        let result = self.add(other)?;
        let result = self.cast_inplace_result(result)?;

        self.commit_snapshot("add_", result)
    }
}

binary_operators!(Add::add, AddAssign::add_assign, add, add_);

scalar_rhs::scalar_methods!(
    0,
    add_scalar,
    add_scalar_,
    add_scalar_complex,
    add_scalar_complex_,
    add_scalar_complex128,
    add_scalar_complex128_,
    "add"
);

mod kernels;
#[cfg(test)]
mod tests;
