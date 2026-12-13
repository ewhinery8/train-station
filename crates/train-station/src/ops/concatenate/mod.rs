//! Concatenate along an existing dimension. Not [`Tensor::stack`].

pub(super) mod place;
mod promotion;

pub(super) use backward::gradient::in_primal_dtype;
pub(super) use promotion::compose_dtype;
mod backward;
#[cfg(test)]
mod tests;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelOutcome,
    KernelSignature, partition_contiguous,
};
use crate::layout::{Layout, wrap_dim};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::copy::{host_width, tile_configurations, tile_isa};
use crate::ops::shared::copy_tiles::has_register_tiles;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

use place::Piece;

/// Concatenate equal-rank tensors along one axis.
///
/// Shapes must match off that axis. A size-0 axis adds nothing; it does not
/// broadcast against a size-1 axis. Rank 0 is rejected. Mixed dtypes promote
/// to their common type before placement, without an intermediate tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Concatenate {
    dim: usize,
}

const CONCATENATE: OperationIdentity = OperationIdentity {
    name: "concatenate",
    version: "1.0.0",
};

impl Operation for Concatenate {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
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
        let first = inputs.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Shape, "concatenate expects a non-empty list")
        })?;
        let dtype = compose_dtype(inputs)?;
        let width = dtype.element_stride();

        if first.rank() == 0 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "zero-dimensional tensor cannot be concatenated",
            ));
        }
        if *dim >= first.rank() {
            return Err(TensorError::new(
                ErrorKind::Index,
                "concatenate dimension is out of range",
            ));
        }

        let total = cat_extent(inputs, *dim)?;
        let mut shape = first.shape().to_vec();
        shape[*dim] = total;

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            Layout::from_shape(&shape, width)?,
            CPU_DEVICE,
        )))
    }

    fn key(dim: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

impl Differentiation for Concatenate {
    const SAVE: SaveRequirements =
        SaveRequirements::new(SaveSet::none(usize::MAX), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(usize::MAX);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<usize>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: backward::gradient::save,
            vjp: backward::gradient::requested,
        });

    fn vjp(
        dim: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = cotangents.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "concatenate cotangent is missing")
        })?;

        let mut start = 0usize;
        let mut gradients = Vec::with_capacity(saved.len());
        for save in saved {
            let extent = save.layout().shape()[*dim];
            let part = cotangent.slice(
                *dim as isize,
                crate::layout::SliceRange::new(start, start + extent),
            )?;
            gradients.push(backward::gradient::in_primal_dtype(part, save.dtype())?);
            start += extent;
        }

        Ok(gradients)
    }
}

/// CPU concatenate kernel; `ISA` selects scalar (0), SSE2 (1), or AVX2 (2) tiles.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ConcatenateCpuKernel<const ISA: u8 = 0>;

// SAFETY: exclusive packed output; each source encoding is initialized; fresh
// output storage does not alias any input allocation.
unsafe impl<const ISA: u8> Kernel for ConcatenateCpuKernel<ISA> {
    type Attributes = usize;

    fn configurations(&self, _dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        tile_configurations(query, tile_isa::<ISA>())
    }

    fn supports(&self, _dim: &usize, signature: KernelSignature<'_>) -> bool {
        supports_compose(signature) && (ISA == 0 || tiled_sources(signature))
    }

    fn run(&self, dim: &usize, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run_compose((*dim, false, tile_isa::<ISA>()), &mut call)
    }
}

pub(crate) fn install_concatenate(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Concatenate>(OperationSpec {
        identity: CONCATENATE,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::AtLeast(1),
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        CONCATENATE,
        ("concatenate_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        ConcatenateCpuKernel::<0>,
    )?;
    register_cpu_kernel(
        builder,
        CONCATENATE,
        ("concatenate_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        ConcatenateCpuKernel::<1>,
    )?;
    register_cpu_kernel(
        builder,
        CONCATENATE,
        ("concatenate_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        ConcatenateCpuKernel::<2>,
    )?;

    builder.register_differentiation::<Concatenate>()
}

impl Tensor {
    /// Concatenates `tensors` along the existing axis `dim` (`torch.cat`).
    ///
    /// Ranks must match and every other axis must match. Use [`Tensor::stack`] to join along a new
    /// axis.
    ///
    /// A 0-size axis contributes 0 to that output extent. It does not broadcast
    /// with a 1-size axis, so 0 with 1 along the concatenated axis yields their
    /// sum, not 0. Rank-0 inputs error. Mixed dtypes promote to a common dtype.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for an empty list, a rank-0 input, or a ragged
    /// neighbor. [`ErrorKind::Index`] if `dim` is outside the rank. [`ErrorKind::Dtype`] for an
    /// unsupported common dtype. [`ErrorKind::Device`] for inputs on different devices or a
    /// non-CPU input.
    pub fn concatenate(tensors: &[&Tensor], dim: isize) -> Result<Self, TensorError> {
        let first = tensors.first().copied().ok_or_else(|| {
            TensorError::new(ErrorKind::Shape, "concatenate expects a non-empty list")
        })?;

        if first.rank() == 0 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "zero-dimensional tensor cannot be concatenated",
            ));
        }

        let dim = wrap_dim(dim, first.rank())?;
        first.apply_inputs(Concatenate { dim }, &tensors[1..])
    }
}

fn cat_extent(inputs: &[TensorSpec<&Layout>], dim: usize) -> Result<usize, TensorError> {
    let first = &inputs[0];
    let mut total = 0usize;

    for input in inputs {
        if input.device != first.device {
            return Err(TensorError::new(
                ErrorKind::Device,
                "concatenate inputs must share a device",
            ));
        }
        if input.rank() != first.rank() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "concatenate inputs must share a rank",
            ));
        }

        for axis in 0..first.rank() {
            if axis != dim && input.shape()[axis] != first.shape()[axis] {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "concatenate shapes must match except on the concatenated axis",
                ));
            }
        }

        total = total
            .checked_add(input.shape()[dim])
            .ok_or_else(|| TensorError::new(ErrorKind::Layout, "concatenate extent overflowed"))?;
    }

    Ok(total)
}

pub(super) fn supports_compose(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    if inputs.is_empty() || outputs.len() != 1 {
        return false;
    }

    let output = &outputs[0];
    let width = host_width(output.dtype);
    let Some(width) = width else {
        return false;
    };

    if output.device != CPU_DEVICE
        || !output.layout.is_contiguous()
        || output.layout.byte_offset() != 0
        || output.layout.element_stride() != width
    {
        return false;
    }

    let mut numel = 0usize;
    for input in inputs {
        if host_width(input.dtype).is_none() || input.device != CPU_DEVICE {
            return false;
        }
        numel = numel.saturating_add(input.layout.numel());
    }

    numel == output.layout.numel()
        && compose_dtype(inputs).is_ok_and(|dtype| dtype.identity() == output.dtype)
}

pub(super) fn tiled_sources(signature: KernelSignature<'_>) -> bool {
    signature
        .inputs
        .iter()
        .any(|input| has_register_tiles(input.layout) && input.dtype == signature.outputs[0].dtype)
}

pub(super) fn run_compose(
    placement: (usize, bool, IsaLane),
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let (dim, insert, isa) = placement;
    let output_spec = call.outputs()[0].spec();
    let output_dtype = output_spec.dtype;
    let width = host_width(output_dtype).expect("supports checked the dtype");
    let destination_layout = output_spec.layout;
    let destination = call.outputs()[0].as_mut_ptr();
    let mut start = 0usize;
    let sources: Vec<_> = call
        .inputs()
        .iter()
        .map(|input| {
            let layout = input.spec().layout;
            let piece = Piece {
                source: input.as_ptr(),
                source_layout: layout,
                destination,
                destination_layout,
                dim,
                start,
                width,
                conversion: promotion::conversion(input.spec().dtype, output_dtype),
            };
            start += if insert { 1 } else { layout.shape()[dim] };
            piece
        })
        .collect();

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers()) as usize;
    let stack_inner_runs = insert
        && call.configuration().is_some_and(|configuration| {
            configuration.identity().name() == place::STACK_INNER_RUNS
        });

    let copy = |rank| {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();

        let (start, end) = partition_contiguous(destination_layout.numel(), rank, workers);
        let mut base = 0;
        for piece in &sources {
            let next = base + piece.source_layout.numel();
            let low = start.max(base);
            let high = end.min(next);
            if low < high {
                // SAFETY: initialized sources, disjoint packed output slices,
                // disjoint rank ranges within each piece, joined before return.
                unsafe {
                    if stack_inner_runs {
                        place::place_stack_piece(*piece, (low - base, high - base), isa);
                    } else {
                        place::place_piece(*piece, (low - base, high - base), isa);
                    }
                }
            }
            base = next;
        }
    };

    if workers == 1 {
        copy(0);
    } else {
        call.run_ranked(workers, copy)?;
    }

    Ok(KernelOutcome::Ready)
}
