//! `masked_select`: the elements under a Bool mask, as a rank-1 tensor.
//!
//! The output length depends on the mask contents, so the operation resolves
//! it before it returns a tensor: [`Operation::discover`] evaluates the mask,
//! counts its selected positions per block, and the kernel and the adjoint
//! place every element from that table. The mask is the one input that is
//! evaluated at the call; the source stays deferred.

mod backward;
pub(crate) mod blocks;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod expand;
pub(crate) mod kernels;
#[cfg(test)]
mod tests;

use crate::dtype::{BOOL_DTYPE, NUMERIC_DTYPES};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveRequirements,
    SaveSet, SavedOrigin, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::infer_broadcast;
use crate::ops::shared::index_lines::{first_cotangent, missing_gradient, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, PAIR_EDGES, PAIR_SAVE};
use crate::ops::shared::scatter::adjoint::index_save;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

pub use blocks::Blocks;
pub use kernels::cpu::{MaskedSelectCpuAvx2Kernel, MaskedSelectCpuKernel};

use blocks::discover_blocks;

/// What discovery learned: nothing yet, or the selected count and its block table.
///
/// `Pending` exists only between construction and [`Operation::discover`]; no
/// tensor is ever created from it.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Discovery {
    /// Mask contents have not yet been evaluated.
    Pending,
    /// Mask evaluation has fixed the output length and routing table.
    Resolved {
        /// Number of selected elements after broadcasting.
        count: usize,
        /// Per-block selected counts used to locate each block's output range.
        blocks: Blocks,
    },
}

/// Functional `masked_select`. The attributes carry the discovery result.
///
/// Inputs are the source and the Bool mask, broadcast against each other. The
/// output is the source elements at the mask's true positions in row-major
/// order. Not `masked_scatter`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct MaskedSelect {
    discovery: Discovery,
}

pub(super) const MASKED_SELECT: OperationIdentity = OperationIdentity {
    name: "masked_select",
    version: "1.0.0",
};

impl Operation for MaskedSelect {
    type Attributes = Discovery;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.discovery
    }

    fn discover(self, inputs: &[&Tensor]) -> Result<Self, TensorError> {
        // Registration fixes two inputs on host dtypes and cpu.
        let (source, mask) = (inputs[0], inputs[1]);
        if mask.dtype().identity() != BOOL_DTYPE.identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "masked_select requires a bool mask",
            ));
        }

        let common = infer_broadcast(source.shape(), mask.shape(), 1)?;
        let lease = Value::realize(mask.value())?;
        // SAFETY: the lease covers the realized mask for its layout, and
        // `common` is the shape the mask broadcasts to.
        let blocks = unsafe { discover_blocks(mask.layout(), common.shape(), lease.as_ptr()) };
        drop(lease);

        Ok(Self {
            discovery: Discovery::Resolved {
                count: blocks.total(),
                blocks,
            },
        })
    }

    fn infer(
        discovery: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let Discovery::Resolved { count, .. } = discovery else {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "masked_select output length was not discovered",
            ));
        };

        let source = &inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            source.dtype,
            Layout::from_shape(&[*count], source.layout_ref().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(_discovery: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for MaskedSelect {
    const SAVE: SaveRequirements = PAIR_SAVE;
    const EDGES: SaveSet = PAIR_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<Discovery>> = Some(RequestedDifferentiation {
        save: index_save,
        vjp: select_requested,
    });

    fn vjp(
        discovery: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let Discovery::Resolved { blocks, .. } = discovery else {
            return Err(missing_gradient("masked_select", "was never discovered"));
        };
        let seed = first_cotangent("masked_select", cotangents)?;
        let source = saved_input(saved, "masked_select", (0, "source is missing"))?;
        let mask = saved_input(saved, "masked_select", (1, "mask is missing"))?.tensor()?;

        let gradient =
            backward::masked_select_adjoint(seed, &mask, (blocks, source.layout().shape()))?;
        Ok(vec![gradient, Tensor::zeros(&[])?])
    }
}

fn select_requested(
    discovery: &Discovery,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }
    let Discovery::Resolved { blocks, .. } = discovery else {
        return Err(missing_gradient("masked_select", "was never discovered"));
    };

    let seed = first_cotangent("masked_select", request.cotangents())?;
    let source = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| missing_gradient("masked_select", "source is missing"))?;
    let mask = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| missing_gradient("masked_select", "mask is missing"))?
        .tensor()?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: backward::masked_select_adjoint(seed, &mask, (blocks, source.layout().shape()))?,
    }])
}

pub(crate) fn install_masked_select(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<MaskedSelect>(OperationSpec {
        identity: MASKED_SELECT,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: crate::operation::FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::cpu::install_kernel(builder)?;
    builder.register_differentiation::<MaskedSelect>()
}

impl Tensor {
    /// The selected count and per-block counts that [`Tensor::masked_select`] discovers for
    /// `mask` (`validation` feature only).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Device`] for a non-CPU operand, [`ErrorKind::Dtype`] for a non-Bool mask and
    /// [`ErrorKind::Shape`] when the shapes do not broadcast.
    #[cfg(feature = "validation")]
    pub fn masked_select_discovery(&self, mask: &Tensor) -> Result<Discovery, TensorError> {
        if self.device().identity() != CPU_DEVICE || mask.device().identity() != CPU_DEVICE {
            return Err(TensorError::new(
                ErrorKind::Device,
                "masked_select discovery requires CPU operands",
            ));
        }

        let operation = MaskedSelect {
            discovery: Discovery::Pending,
        }
        .discover(&[self, mask])?;
        Ok(operation.discovery)
    }

    /// The elements of `self` where `mask` is true, as a rank-1 tensor
    /// (`torch.masked_select`).
    ///
    /// `self` and `mask` broadcast against each other (both may expand); the result lists the true
    /// positions of the common shape in row-major order, and a nonzero mask byte counts as true.
    /// `mask` must be Bool. The mask is evaluated at the call, in one counting pass, to fix the
    /// result length; it is the only input evaluated at the call, and the mask producer is a fusion
    /// barrier. An unselected NaN or infinity is only read, never changed. The backward pass writes
    /// the incoming gradient back to the selected positions of the common shape and `+0` elsewhere,
    /// summed onto `self`'s shape if it was broadcast.
    ///
    /// All built-in value dtypes are supported; there is no `out=`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a non-Bool mask. [`ErrorKind::Shape`] when the
    /// shapes do not broadcast. [`ErrorKind::Device`] for a non-CPU operand. A failure
    /// producing the mask propagates here.
    pub fn masked_select(&self, mask: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(
            MaskedSelect {
                discovery: Discovery::Pending,
            },
            &[mask],
        )
    }
}
