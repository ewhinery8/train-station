//! Exact-size packed copy. Not [`Tensor::contiguous`].

#[cfg(test)]
mod tests;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::copy::{host_width, require_host, run_copy, tile_configurations, tile_isa};
use crate::ops::shared::copy_tiles::has_register_tiles;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES, unit_attrs};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Fresh packed copy at the logical byte count.
///
/// Dispatch checks this operation out with [`crate::memory::Pool::checkout_unique_exact`],
/// so a size-class neighbor is not reused. [`Tensor::contiguous`] may return
/// `self.clone()` and keep an oversized parent.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct Compact;

const COMPACT: OperationIdentity = OperationIdentity {
    name: "compact",
    version: "1.0.0",
};

impl Operation for Compact {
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
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "compact requires one input"))?;
        let width = require_host(input)?;

        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), width)?,
            CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Compact {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<()>> =
        Some(crate::ops::copy::COPY_REQUESTED);

    fn vjp(
        _attributes: &Self::Attributes,
        _saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "compact cotangent is missing"))?;
        Ok(vec![cotangent.detach()])
    }
}

/// CPU compact kernel; `ISA` selects scalar (0), SSE2 (1), or AVX2 (2) tiles.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CompactCpuKernel<const ISA: u8 = 0>;

// SAFETY: exclusive packed destination; source encodings are initialized;
// the exact checkout does not alias the source allocation.
unsafe impl<const ISA: u8> Kernel for CompactCpuKernel<ISA> {
    type Attributes = ();

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        tile_configurations(query, tile_isa::<ISA>())
    }

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let Some(width) = outputs.first().and_then(|output| host_width(output.dtype)) else {
            return false;
        };
        inputs.len() == 1
            && outputs.len() == 1
            && (ISA == 0 || has_register_tiles(inputs[0].layout))
            && inputs[0].dtype == outputs[0].dtype
            && inputs[0].device == CPU_DEVICE
            && outputs[0].device == CPU_DEVICE
            && inputs[0].layout.numel() == outputs[0].layout.numel()
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && outputs[0].layout.element_stride() == width
    }

    fn run(&self, _attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let width = host_width(call.inputs()[0].spec().dtype).expect("supports checked dtype");
        run_copy(width, tile_isa::<ISA>(), call)
    }
}

pub(crate) fn install_compact(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Compact>(OperationSpec {
        identity: COMPACT,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        COMPACT,
        ("compact_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        CompactCpuKernel::<0>,
    )?;
    register_cpu_kernel(
        builder,
        COMPACT,
        ("compact_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        CompactCpuKernel::<1>,
    )?;
    register_cpu_kernel(
        builder,
        COMPACT,
        ("compact_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        CompactCpuKernel::<2>,
    )?;

    builder.register_differentiation::<Compact>()
}

impl Tensor {
    /// Copies this tensor into a fresh packed allocation of exact size.
    ///
    /// Unlike [`Tensor::contiguous`], this does not return `self` when the
    /// layout is already packed, and it does not keep an oversized size-class
    /// parent. Every supported dtype is copied by element width.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a dtype outside the built-in dtypes, [`ErrorKind::Device`] for a
    /// non-CPU tensor and [`ErrorKind::Allocation`] if the output cannot be allocated.
    pub fn compact(&self) -> Result<Self, TensorError> {
        self.apply(Compact)
    }
}
