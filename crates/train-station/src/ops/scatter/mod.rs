//! `scatter`: write elements of a source along one axis at the positions of an I32 or I64 index.

pub(super) mod backward;
mod kernels;
#[cfg(test)]
pub(in crate::ops) mod tests;

pub use kernels::cpu::ScatterCpuKernel;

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
use crate::ops::shared::index_lines::{first_cotangent, missing_gradient, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, TRIPLE_EDGES, TRIPLE_SAVE};
use crate::ops::shared::scatter::adjoint::{
    Adjoint, Routing, cotangent_and_index, index_save, infer_scatter, overwritten_base,
    source_gradient,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// The arguments of `scatter`, `scatter_add` and their in-place forms.
///
/// `index` is an I32 or I64 tensor with the target's rank (a scalar counts as rank 1)
/// that is no larger than the target on every axis but `dim` and no larger than
/// `source` on every axis. Each element of `source` at an index position is written
/// to the target slot that index names along `dim`; `source` is not broadcast, so
/// a smaller one is a shape error, and a larger one is read only inside the
/// index's extent.
#[derive(Clone, Copy)]
pub struct Scatter<'a> {
    /// Axis along which index values select destination positions.
    pub dim: isize,
    /// I32 or I64 destination indices with the target's rank.
    pub index: &'a Tensor,
    /// Values read over the index tensor's logical extent.
    pub source: &'a Tensor,
}

impl std::fmt::Debug for Scatter<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Scatter")
            .field("dim", &self.dim)
            .field("index_shape", &self.index.shape())
            .field("src_shape", &self.source.shape())
            .finish()
    }
}

/// Functional `scatter` along a wrapped axis. The attribute is the axis.
///
/// Inputs are the target, the index and the source. The output is a packed
/// copy of the target with the indexed slots overwritten; when several index
/// positions name one slot the last in logical (row-major) order wins.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ScatterAssign {
    dim: usize,
}

pub(super) const SCATTER: OperationIdentity = OperationIdentity {
    name: "scatter",
    version: "1.0.0",
};

impl Operation for ScatterAssign {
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
        infer_scatter("scatter", *dim, inputs)
    }

    fn key(dim: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

/// The gradient of input `ordinal` (the target, or else the source): shared by the
/// legacy and the requested derivative. `source_shape` is read only for the source.
fn scatter_gradient<'a>(
    adjoint: Adjoint<'_>,
    ordinal: usize,
    source_shape: impl FnOnce() -> Result<&'a [usize], TensorError>,
) -> Result<Tensor, TensorError> {
    if ordinal == 0 {
        overwritten_base(adjoint)
    } else {
        source_gradient(adjoint, source_shape()?, Routing::Last)
    }
}

fn scatter_requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let (seed, index) = cotangent_and_index("scatter", request)?;
    let adjoint = Adjoint {
        operation: "scatter",
        dim: *dim,
        cotangent: seed,
        index: &index,
    };

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = scatter_gradient(adjoint, ordinal, || {
            request
                .saved(SavedOrigin::input(2))
                .map(|source| source.layout().shape())
                .ok_or_else(|| missing_gradient("scatter", "src layout is missing"))
        })?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

impl Differentiation for ScatterAssign {
    const SAVE: SaveRequirements = TRIPLE_SAVE;
    const EDGES: SaveSet = TRIPLE_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<usize>> = Some(RequestedDifferentiation {
        save: index_save,
        vjp: scatter_requested,
    });

    /// The target gradient is the cotangent with every overwritten slot zeroed;
    /// the source gradient routes each destination's cotangent to its last
    /// writer only and gives `+0` to the writes that were overwritten.
    fn vjp(
        dim: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = first_cotangent("scatter", cotangents)?;
        let index = saved_input(saved, "scatter", (1, "index is missing"))?.tensor()?;
        let source = saved_input(saved, "scatter", (2, "src is missing"))?;

        let adjoint = Adjoint {
            operation: "scatter",
            dim: *dim,
            cotangent: seed,
            index: &index,
        };
        let source_shape = || Ok(source.layout().shape());

        Ok(vec![
            scatter_gradient(adjoint, 0, source_shape)?,
            Tensor::zeros(&[])?,
            scatter_gradient(adjoint, 2, source_shape)?,
        ])
    }
}

pub(crate) fn install_scatter(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<ScatterAssign>(OperationSpec {
        identity: SCATTER,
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
    builder.register_differentiation::<ScatterAssign>()
}

impl Tensor {
    /// Write `args.source` into a copy of this tensor at the positions `args.index`
    /// names along `args.dim` (`torch.scatter`, `Tensor.scatter`).
    ///
    /// `out[index[i][j][k]][j][k] = source[i][j][k]` for `dim = 0`, and so on; every
    /// other slot keeps its value, including `-0`, NaN and infinities. The result
    /// has this tensor's shape. When several index positions name one slot, the
    /// **last in logical (row-major) order wins**, for every worker count: a slot
    /// and all of its writers lie in one column of the index, and a column is
    /// written in ascending order by one worker. `args.index` must be I32 or I64, have
    /// this tensor's rank (a scalar counts as rank 1), be no larger than this
    /// tensor on every axis but `dim` and no larger than `args.source` on every
    /// axis; each index must lie in `0..self.size(dim)`, and a negative index is
    /// an error, not a wrap. An index without elements writes nothing.
    ///
    /// The backward pass gives this tensor the cotangent with every written slot
    /// zeroed and gives `source` the cotangent of its destination **only if it is
    /// the last writer** of that slot; an overwritten write and any `source`
    /// element outside the index's extent get `+0`. (PyTorch gathers the
    /// cotangent to every duplicate.)
    ///
    /// The index dtype is checked even for empty indices. `self` and `source`
    /// may be any matching built-in dtype. A bad index is reported **at
    /// realization**, at the lowest row-major position for every worker count.
    ///
    /// # Errors
    ///
    /// [`crate::error::ErrorKind::Index`] for an out-of-range `dim` or, at
    /// realization, an index outside `0..self.size(dim)`.
    /// [`crate::error::ErrorKind::Dtype`] for an index outside I32/I64 or a `source` of
    /// another dtype. [`crate::error::ErrorKind::Shape`] when the index does not
    /// fit.
    pub fn scatter(&self, args: Scatter<'_>) -> Result<Self, TensorError> {
        let dim = wrap_dim(args.dim, self.rank())?;
        self.apply_inputs(ScatterAssign { dim }, &[args.index, args.source])
    }

    /// In-place [`Self::scatter`] (`Tensor.scatter_`): rebinds this handle to the result.
    ///
    /// The write lands in a new packed buffer, so other views of the previous
    /// allocation (including a view that `args.source` reads) keep their bytes;
    /// PyTorch writes through to the shared storage and rejects overlapping
    /// operands. A failed call (a bad index, a shape or dtype error, an
    /// allocation or launch failure) leaves this handle, its aliases and its
    /// generation unchanged.
    ///
    /// # Errors
    ///
    /// Those of [`Self::scatter`], and [`crate::error::ErrorKind::Gradient`] for
    /// a requires-grad leaf while recording is on.
    pub fn scatter_(&mut self, args: Scatter<'_>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.scatter(args)?;
        self.commit_snapshot("scatter_", result)
    }
}
