//! `index_select`: whole slices along one axis chosen by an I32 or I64 vector.

mod backward;
mod kernels;
#[cfg(test)]
mod tests;

pub use kernels::cpu::IndexSelectCpuKernel;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::{Layout, wrap_dim};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::index_lines::{first_cotangent, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, PAIR_EDGES, PAIR_SAVE};
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Functional `index_select` along a wrapped axis. The attribute is the axis.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct IndexSelect {
    dim: usize,
}

pub(super) const INDEX_SELECT: OperationIdentity = OperationIdentity {
    name: "index_select",
    version: "1.0.0",
};

impl Operation for IndexSelect {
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

        if index.rank() > 1 {
            return Err(TensorError::new(
                ErrorKind::Index,
                "index_select index must be a vector",
            ));
        }

        let count = index.layout_ref().numel();
        if table.rank() == 0 && count != 1 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!("index_select of a scalar needs exactly one index, got {count}"),
            ));
        }

        if crate::ops::gather::index::width(index.dtype).is_none() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "index_select requires an i32 or i64 index",
            ));
        }

        let mut shape = Small::<usize, INLINE_RANK>::filled(table.rank(), 0);
        shape.as_mut_slice().copy_from_slice(table.shape());
        if table.rank() != 0 {
            shape.as_mut_slice()[*dim] = count;
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            table.dtype,
            Layout::from_shape(shape.as_slice(), table.layout_ref().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(dim: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

impl Differentiation for IndexSelect {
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
        let seed = first_cotangent("index_select", cotangents)?;
        let source = saved_input(saved, "index_select", (0, "source is missing"))?;
        let index = saved_input(saved, "index_select", (1, "index is missing"))?.tensor()?;
        let gradient =
            backward::index_select_adjoint(seed, &index, (source.layout().shape(), *dim))?;

        Ok(vec![gradient, Tensor::zeros(&[])?])
    }
}

pub(crate) fn install_index_select(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<IndexSelect>(OperationSpec {
        identity: INDEX_SELECT,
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
    builder.register_differentiation::<IndexSelect>()
}

impl Tensor {
    /// Select slices along `dim` (`torch.index_select`, `Tensor.index_select`).
    ///
    /// The result has `self`'s shape with `dim` resized to the number of
    /// indices; `index` must be an I32 or I64 vector (a scalar index counts as one
    /// element). A scalar `self` needs exactly one index and stays a scalar.
    /// Each index must lie in `0..self.size(dim)`; a negative index is an
    /// error, not a wrap. Indices are checked whenever there is at least one,
    /// even if the result has no elements. The backward pass adds each slice of
    /// the cotangent into its source slice, so a repeated index sums in
    /// ascending order.
    ///
    /// Values may have any built-in dtype. Half gradients accumulate in F32
    /// and round once to the primal dtype; real and complex gradients retain
    /// their precision. Only index data and source layout are saved.
    /// There is no output-buffer overload.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an out-of-range `dim`, an index of rank above
    /// one (as `IndexError` in ATen) or, at realization, an index outside
    /// `0..self.size(dim)` (the lowest position is reported, the same for every
    /// worker count). [`ErrorKind::Dtype`] for an index outside I32/I64.
    /// [`ErrorKind::Shape`] for a scalar `self` with other than one index.
    pub fn index_select(&self, dim: isize, index: &Tensor) -> Result<Self, TensorError> {
        let dim = wrap_dim(dim, self.rank())?;
        self.apply_inputs(IndexSelect { dim }, &[index])
    }
}
