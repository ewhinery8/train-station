//! `masked_scatter_`: write consecutive source elements where a Bool mask is true.
//!
//! Like `masked_select`, the operation reads its mask once at the call
//! ([`Operation::discover`]): the per-block count of true positions fixes where
//! each block starts in the source, lets the kernel and the adjoint run blocks
//! independently, and decides before any input is evaluated whether the source
//! is long enough. The mask is the one input evaluated at the call.

mod backward;
mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::cpu::MaskedScatterCpuKernel;

use crate::dtype::{BOOL_DTYPE, NUMERIC_DTYPES};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveRequirements,
    SaveSet, SavedOrigin, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::masked_fill::MaskedFill;
use crate::ops::masked_select::Discovery;
use crate::ops::masked_select::blocks::discover_blocks;
use crate::ops::shared::index_lines::{
    first_cotangent, fits_target, missing_gradient, saved_input,
};
use crate::ops::shared::predicate::{CPU_DEVICES, TRIPLE_EDGES, TRIPLE_SAVE};
use crate::ops::shared::scatter::adjoint::index_save;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Out-of-place masked scatter (`torch.masked_scatter`): a packed copy of the target whose
/// true-mask positions, in row-major order, take consecutive elements of the source in its
/// logical row-major order. [`Tensor::masked_scatter_`] rebinds its handle to the result.
///
/// Inputs are the target, the Bool mask and the source. The mask broadcasts
/// onto the target and the target never expands.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct MaskedScatter {
    discovery: Discovery,
}

impl MaskedScatter {
    /// The operation before discovery; [`Operation::discover`] resolves the mask at the call.
    #[inline]
    pub const fn new() -> Self {
        Self {
            discovery: Discovery::Pending,
        }
    }
}

impl Default for MaskedScatter {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

pub(super) const MASKED_SCATTER: OperationIdentity = OperationIdentity {
    name: "masked_scatter",
    version: "1.0.0",
};

impl Operation for MaskedScatter {
    type Attributes = Discovery;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.discovery
    }

    fn discover(self, inputs: &[&Tensor]) -> Result<Self, TensorError> {
        // Registration fixes three inputs on host dtypes and cpu.
        let (target, mask, source) = (inputs[0], inputs[1], inputs[2]);
        if mask.dtype().identity() != BOOL_DTYPE.identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "masked_scatter_ requires a bool mask",
            ));
        }
        if source.dtype().identity() != target.dtype().identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "masked_scatter_ requires self and source of one dtype",
            ));
        }
        if !fits_target(mask.shape(), target.shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "masked_scatter_ mask {:?} must broadcast to the target {:?}",
                    mask.shape(),
                    target.shape()
                ),
            ));
        }

        let lease = Value::realize(mask.value())?;
        // SAFETY: the lease covers the realized mask for its layout, and the
        // target's shape is the shape the mask broadcasts to.
        let blocks = unsafe { discover_blocks(mask.layout(), target.shape(), lease.as_ptr()) };
        drop(lease);
        let count = blocks.total();

        if count > source.numel() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "masked_scatter_ source has {} elements but the mask selects {count}",
                    source.numel()
                ),
            ));
        }

        Ok(Self {
            discovery: Discovery::Resolved { count, blocks },
        })
    }

    fn infer(
        discovery: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if matches!(discovery, Discovery::Pending) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "masked_scatter_ mask was not discovered",
            ));
        }

        let target = &inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            target.dtype,
            Layout::from_shape(target.shape(), target.layout_ref().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(_discovery: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

fn scatter_requested(
    discovery: &Discovery,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = first_cotangent("masked_scatter_", request.cotangents())?;
    let mask = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| missing_gradient("masked_scatter_", "mask is missing"))?
        .tensor()?;

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = backward::gradient((discovery, seed, &mask), ordinal, || {
            request
                .saved(SavedOrigin::input(2))
                .map(|source| source.layout().shape())
                .ok_or_else(|| missing_gradient("masked_scatter_", "source layout is missing"))
        })?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

impl Differentiation for MaskedScatter {
    const SAVE: SaveRequirements = TRIPLE_SAVE;
    const EDGES: SaveSet = TRIPLE_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<Discovery>> = Some(RequestedDifferentiation {
        save: index_save,
        vjp: scatter_requested,
    });

    /// The target keeps the cotangent where the mask is false; the source
    /// receives the cotangent of the true positions in order, `+0` for the
    /// source elements the mask did not consume.
    fn vjp(
        discovery: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = first_cotangent("masked_scatter_", cotangents)?;
        let mask = saved_input(saved, "masked_scatter_", (1, "mask is missing"))?.tensor()?;
        let source = saved_input(saved, "masked_scatter_", (2, "source is missing"))?;
        let source_shape = || Ok(source.layout().shape());

        Ok(vec![
            backward::gradient((discovery, seed, &mask), 0, source_shape)?,
            Tensor::zeros(&[])?,
            backward::gradient((discovery, seed, &mask), 2, source_shape)?,
        ])
    }
}

pub(crate) fn install_masked_scatter(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<MaskedScatter>(OperationSpec {
        identity: MASKED_SCATTER,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(3),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::cpu::install_kernel(builder)?;
    builder.register_differentiation::<MaskedScatter>()
}

impl Tensor {
    /// Copies consecutive elements of `source` into the positions of `self` where `mask` is true
    /// (`torch.Tensor.masked_scatter_`).
    ///
    /// The true positions of `mask`, in `self`'s row-major order, receive the elements of `source`
    /// in its logical row-major order. `mask` must be Bool (a nonzero byte counts as true) and
    /// broadcast to `self`'s shape. `source` must have `self`'s dtype and at least as many elements
    /// as the mask selects, counting a broadcast mask's repeats; its shape and layout are free. An
    /// unselected NaN, infinity or `-0` is copied unchanged.
    ///
    /// The mask is evaluated at the call, so its producer is not fused with later work.
    ///
    /// The gradient to `self` is the incoming gradient with the true positions zeroed; `source`
    /// receives the incoming gradient at the true positions in order (`+0` for elements the mask
    /// did not consume).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a non-Bool mask or a `source` of another dtype.
    /// [`ErrorKind::Shape`] if the mask does not broadcast to `self`'s shape or `source` has fewer
    /// elements than the mask selects. [`ErrorKind::Device`] for a non-CPU operand.
    /// [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is on.
    /// A failure producing the mask propagates. A failed call leaves `self` unchanged.
    pub fn masked_scatter_(&mut self, mask: &Tensor, source: &Tensor) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.apply_inputs(MaskedScatter::new(), &[mask, source])?;
        self.commit_snapshot("masked_scatter_", result)
    }
}

/// The target gradient `masked_fill(cotangent, mask, 0)`, shared by the adjoints.
fn zero_selected(seed: &Tensor, mask: &Tensor) -> Result<Tensor, TensorError> {
    seed.apply_inputs(MaskedFill::new(0.0), &[mask])
}
