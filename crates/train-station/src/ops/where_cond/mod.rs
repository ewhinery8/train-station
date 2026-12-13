//! `where_cond`. Bool selection with a three-way broadcast. The condition has no gradient.

mod backward;
mod kernels;
mod promotion;
#[cfg(test)]
mod tests;

pub use kernels::cpu::{
    WhereCondCpuAvx2Kernel, WhereCondCpuAvx512Kernel, WhereCondCpuScalarKernel,
    WhereCondCpuSseKernel,
};

use crate::dtype::BOOL_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::broadcast::infer_broadcast3;
use crate::ops::shared::predicate::{
    CPU_DEVICES, NUMERIC_DTYPES, TRIPLE_EDGES, TRIPLE_SAVE, unit_attrs,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Elementwise select by a Bool condition (`torch.where`). Input 0 is the true value, input 1
/// the condition and input 2 the false value, in the order [`Tensor::where_cond`] passes them.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct WhereCond;

pub(super) const WHERE: OperationIdentity = OperationIdentity {
    name: "where_cond",
    version: "1.0.0",
};

impl Operation for WhereCond {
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
        let [taken, condition, other] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "where_cond requires three inputs",
            ));
        };

        let dtype = promotion::result_dtype(taken, other)?;

        if condition.dtype != BOOL_DTYPE.identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "where_cond condition requires bool",
            ));
        }

        if taken.device != crate::runtime::CPU_DEVICE
            || condition.device != crate::runtime::CPU_DEVICE
            || other.device != crate::runtime::CPU_DEVICE
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "where_cond requires cpu",
            ));
        }

        let layout = infer_broadcast3(
            (taken.shape(), condition.shape(), other.shape()),
            dtype.element_stride(),
        )?;

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            crate::runtime::CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for WhereCond {
    const SAVE: SaveRequirements = TRIPLE_SAVE;
    const EDGES: SaveSet = TRIPLE_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: backward::gradient::save,
        vjp: backward::gradient::requested,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::gradient::all(saved, cotangents)
    }
}

pub(crate) fn install_where_cond(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<WhereCond>(OperationSpec {
        identity: WHERE,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(3),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernel(builder)?;
    builder.register_differentiation::<WhereCond>()
}

impl Tensor {
    /// Selects `self` where `condition` is true and `other` otherwise (`torch.where`).
    ///
    /// The condition must be Bool. Value branches accept every built-in dtype;
    /// mixed branches use tensor result-type promotion, with conversion fused into
    /// the selected load. Matching dtypes preserve every stored bit, including NaN
    /// payloads and signed zero. The condition has no gradient edge.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a non-Bool condition, a value dtype that is not built in,
    /// or values without a common dtype.
    /// [`ErrorKind::Shape`] when the three inputs do not broadcast.
    /// [`ErrorKind::Device`] for a non-CPU input.
    pub fn where_cond(&self, condition: &Tensor, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(WhereCond, &[condition, other])
    }
}
