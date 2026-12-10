//! `gather`: pick elements along one axis with a tensor index of its own shape.

pub(super) mod backward;
pub(in crate::ops) mod index;
mod kernels;
mod sum_element;
#[cfg(test)]
pub(in crate::ops) mod tests;

pub use kernels::cpu::GatherCpuKernel;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::{Layout, wrap_dim};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::index_lines::{first_cotangent, nonempty_shape, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, PAIR_EDGES, PAIR_SAVE};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Functional `gather` along a wrapped axis. The attribute is the axis.
///
/// Nonempty indices use I32 or I64. Not `take_along_dim`, and no `sparse_grad`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Gather {
    dim: usize,
}

pub(super) const GATHER: OperationIdentity = OperationIdentity {
    name: "gather",
    version: "1.0.0",
};

/// Whether `index` may gather from a source of shape `table` along `dim`.
///
/// Every axis other than `dim` of the index must not exceed the source's, and
/// the ranks must agree with rank 0 counted as one axis. An index without
/// elements gathers nothing and is not compared, as in ATen.
pub(super) fn fits(table: &[usize], dim: usize, index: &[usize]) -> bool {
    let (table, shape) = (nonempty_shape(table), nonempty_shape(index));
    index.contains(&0)
        || (table.len() == shape.len()
            && dim < table.len()
            && shape
                .iter()
                .zip(table)
                .enumerate()
                .all(|(axis, (&wanted, &available))| axis == dim || wanted <= available))
}

impl Operation for Gather {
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
        // Registration fixes two inputs on host dtypes and cpu.
        let (table, index) = (&inputs[0], &inputs[1]);

        if index.layout_ref().numel() != 0 && self::index::width(index.dtype).is_none() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "gather requires an i32 or i64 index",
            ));
        }

        if !fits(table.shape(), *dim, index.shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "gather index {:?} must have the source's rank {:?} and no larger extent \
                     on any axis other than dimension {dim}",
                    index.shape(),
                    table.shape(),
                ),
            ));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            table.dtype,
            Layout::from_shape(index.shape(), table.layout_ref().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(dim: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

impl Differentiation for Gather {
    const SAVE: SaveRequirements = PAIR_SAVE;
    const EDGES: SaveSet = PAIR_EDGES;
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<usize>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: crate::ops::shared::scatter::adjoint::index_save,
            vjp: backward::requested,
        });

    fn vjp(
        dim: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = first_cotangent("gather", cotangents)?;
        let source = saved_input(saved, "gather", (0, "source is missing"))?;
        let index = saved_input(saved, "gather", (1, "index is missing"))?.tensor()?;
        let gradient = backward::gather_adjoint(seed, &index, (source.layout().shape(), *dim))?;

        Ok(vec![gradient, Tensor::zeros(&[])?])
    }
}

pub(crate) fn install_gather(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Gather>(OperationSpec {
        identity: GATHER,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernel(builder)?;
    builder.register_differentiation::<Gather>()
}

impl Tensor {
    /// Gather values along `dim` (`torch.gather`, `Tensor.gather`).
    ///
    /// `out[i][j][k] = self[index[i][j][k]][j][k]` for `dim = 0`, and so on. The
    /// result has the index's shape. A nonempty `index` must be I32 or I64, have
    /// `self`'s rank (a scalar counts as rank 1), and be no larger than `self` on
    /// every axis but `dim`. Each index must lie in `0..self.size(dim)`; a negative
    /// index is an error, not a wrap. The backward pass scatter-adds, so a repeated
    /// index sums its gradients in ascending order of `dim`.
    ///
    /// Values may have any built-in dtype. Half gradients accumulate in F32
    /// and round once to the primal dtype; real and complex gradients retain
    /// their precision. Only index data and source layout are saved.
    /// There is no sparse gradient or output-buffer overload. Empty indices
    /// skip dtype and shape checks, while `dim` must still be valid, as in ATen.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an out-of-range `dim` or, at realization, an
    /// index outside `0..self.size(dim)` (the lowest position is reported, the
    /// same for every worker count). [`ErrorKind::Dtype`] for a nonempty index
    /// outside I32/I64.
    /// [`ErrorKind::Shape`] when the index does not fit.
    pub fn gather(&self, dim: isize, index: &Tensor) -> Result<Self, TensorError> {
        let dim = wrap_dim(dim, self.rank())?;
        self.apply_inputs(Gather { dim }, &[index])
    }
}
