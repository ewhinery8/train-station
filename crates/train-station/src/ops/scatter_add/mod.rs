//! `scatter_add`: add elements of a source along one axis at the positions of an I32 or I64 index.

mod element;
mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::cpu::ScatterAddCpuKernel;

use crate::error::TensorError;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveRequirements,
    SaveSet, SavedOrigin, SavedValue,
};
use crate::layout::{Layout, wrap_dim};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::scatter::Scatter;
use crate::ops::shared::index_lines::{first_cotangent, missing_gradient, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, TRIPLE_EDGES, TRIPLE_SAVE};
use crate::ops::shared::scatter::adjoint::{
    Adjoint, Routing, cotangent_and_index, index_save, infer_scatter, source_gradient,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Functional `scatter_add` along a wrapped axis. The attribute is the axis.
///
/// Inputs are the target, the index and the source. The output is a packed
/// copy of the target with every indexed source element added to its slot, in
/// ascending logical source order.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ScatterAdd {
    dim: usize,
}

pub(super) const SCATTER_ADD: OperationIdentity = OperationIdentity {
    name: "scatter_add",
    version: "1.0.0",
};

impl Operation for ScatterAdd {
    type Attributes = usize;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.dim
    }

    fn infer(
        dim: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_scatter("scatter_add", *dim, inputs)
    }

    fn key(dim: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

/// The gradient of input `ordinal` (the target, or else the source): shared by the
/// legacy and the requested derivative. `source_shape` is read only for the source.
fn add_gradient<'a>(
    adjoint: Adjoint<'_>,
    ordinal: usize,
    source_shape: impl FnOnce() -> Result<&'a [usize], TensorError>,
) -> Result<Tensor, TensorError> {
    if ordinal == 0 {
        Ok(adjoint.cotangent.clone())
    } else {
        source_gradient(adjoint, source_shape()?, Routing::All)
    }
}

fn add_requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let (seed, index) = cotangent_and_index("scatter_add", request)?;
    let adjoint = Adjoint {
        operation: "scatter_add",
        dim: *dim,
        cotangent: seed,
        index: &index,
    };

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = add_gradient(adjoint, ordinal, || {
            request
                .saved(SavedOrigin::input(2))
                .map(|source| source.layout().shape())
                .ok_or_else(|| missing_gradient("scatter_add", "src layout is missing"))
        })?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

impl Differentiation for ScatterAdd {
    const SAVE: SaveRequirements = TRIPLE_SAVE;
    const EDGES: SaveSet = TRIPLE_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<usize>> = Some(RequestedDifferentiation {
        save: index_save,
        vjp: add_requested,
    });

    /// The target gradient is the cotangent itself; the source gradient gathers
    /// the cotangent of every occurrence's destination.
    fn vjp(
        dim: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = first_cotangent("scatter_add", cotangents)?;
        let index = saved_input(saved, "scatter_add", (1, "index is missing"))?.tensor()?;
        let source = saved_input(saved, "scatter_add", (2, "src is missing"))?;

        let adjoint = Adjoint {
            operation: "scatter_add",
            dim: *dim,
            cotangent: seed,
            index: &index,
        };
        let source_shape = || Ok(source.layout().shape());

        Ok(vec![
            add_gradient(adjoint, 0, source_shape)?,
            Tensor::zeros(&[])?,
            add_gradient(adjoint, 2, source_shape)?,
        ])
    }
}

pub(crate) fn install_scatter_add(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<ScatterAdd>(OperationSpec {
        identity: SCATTER_ADD,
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
    builder.register_differentiation::<ScatterAdd>()
}

impl Tensor {
    /// Adds `args.source` into a copy of this tensor at the positions `args.index`
    /// names along `args.dim` (`torch.scatter_add`).
    ///
    /// `out[index[i][j][k]][j][k] += source[i][j][k]` for `dim = 0`, and so on. Every
    /// source element contributes; a slot that several index positions name
    /// receives its additions in **ascending logical source order** (a slot and
    /// all of its contributions lie in one column of the index, added in
    /// ascending order of `dim` by one worker), so the bytes do not depend on the
    /// worker count and a lone `-0` added to `-0` stays `-0`. The shape, index
    /// and error rules are those of [`Tensor::scatter`].
    ///
    /// The backward pass gives this tensor the incoming gradient unchanged and gives `source` the
    /// gradient of every occurrence's destination (`+0` where the index does not reach).
    ///
    /// Half additions accumulate in F32 and round once on output. Integers wrap
    /// on overflow, and Bool addition is logical OR (the pinned ATen result). The index must be
    /// I32 or I64; there is no `out=`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::scatter`];
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) when `self` and `source` differ in dtype.
    pub fn scatter_add(&self, args: Scatter<'_>) -> Result<Self, TensorError> {
        let dim = wrap_dim(args.dim, self.rank())?;
        self.apply_inputs(ScatterAdd { dim }, &[args.index, args.source])
    }

    /// In-place [`Tensor::scatter_add`]: writes the result into `self`.
    ///
    /// Overlapping operands are allowed, as for [`Tensor::scatter_`].
    ///
    /// # Errors
    ///
    /// As [`Tensor::scatter_add`], plus [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if
    /// `self` is a requires-grad leaf while gradient recording is on. A failed call leaves `self`
    /// unchanged.
    pub fn scatter_add_(&mut self, args: Scatter<'_>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.scatter_add(args)?;
        self.commit_snapshot("scatter_add_", result)
    }
}
