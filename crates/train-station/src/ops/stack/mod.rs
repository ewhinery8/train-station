//! Stack equal shapes on a new dimension. Not [`Tensor::concatenate`].

mod rows;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::layout::{Layout, wrap_dim};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::concatenate::{compose_dtype, run_compose, supports_compose, tiled_sources};
use crate::ops::copy::{tile_configurations, tile_isa};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Insert a new axis and place one input at each index.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Stack {
    dim: usize,
}

const STACK: OperationIdentity = OperationIdentity {
    name: "stack",
    version: "1.0.0",
};

impl Operation for Stack {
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
        let first = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "stack expects a non-empty list"))?;
        let dtype = compose_dtype(inputs)?;
        let width = dtype.element_stride();

        if *dim > first.rank() {
            return Err(TensorError::new(
                ErrorKind::Index,
                "stack dimension is out of range",
            ));
        }

        for input in inputs.iter().skip(1) {
            if input.device != first.device {
                return Err(TensorError::new(
                    ErrorKind::Device,
                    "stack inputs must share a device",
                ));
            }

            if input.shape() != first.shape() {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "stack inputs must share a shape",
                ));
            }
        }

        let mut shape = first.shape().to_vec();
        shape.insert(*dim, inputs.len());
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

impl Differentiation for Stack {
    const SAVE: SaveRequirements =
        SaveRequirements::new(SaveSet::none(usize::MAX), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(usize::MAX);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<usize>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: |_, _, origin| {
                if origin.kind() == crate::gradtrack::SavedOriginKind::Input {
                    crate::gradtrack::SaveKind::Layout
                } else {
                    crate::gradtrack::SaveKind::None
                }
            },
            vjp: backward::gradient::requested,
        });

    fn vjp(
        dim: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let cotangent = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "stack cotangent is missing"))?;

        let mut gradients = Vec::with_capacity(saved.len());
        for (index, save) in saved.iter().enumerate() {
            let part = cotangent.select(*dim as isize, index as i64)?;
            gradients.push(crate::ops::concatenate::in_primal_dtype(
                part,
                save.dtype(),
            )?);
        }

        Ok(gradients)
    }
}

/// CPU kernel for [`Tensor::stack`]; `ISA` selects scalar (0), SSE2 (1) or AVX2 (2) tiles.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct StackCpuKernel<const ISA: u8 = 0>;

// SAFETY: same exclusive packed output contract as concatenate.
unsafe impl<const ISA: u8> Kernel for StackCpuKernel<ISA> {
    type Attributes = usize;

    fn configurations(&self, dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let mut configurations = tile_configurations(query, tile_isa::<ISA>());
        if ISA == 0 && query.mode() == crate::kernel::ConfigurationMode::Seed {
            let serial = configurations.as_slice()[0];
            configurations
                .push(serial.force_alias(crate::ops::concatenate::place::STACK_INNER_RUNS));
            rows::configurations(*dim, query, &mut configurations);
        }

        configurations
    }

    fn supports(&self, _dim: &usize, signature: KernelSignature<'_>) -> bool {
        supports_compose(signature) && (ISA == 0 || tiled_sources(signature))
    }

    fn run(&self, dim: &usize, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if ISA == 0
            && call
                .configuration()
                .is_some_and(|configuration| rows::is_row_band(configuration.identity().name()))
        {
            return rows::run(*dim, &mut call);
        }

        run_compose((*dim, true, tile_isa::<ISA>()), &mut call)
    }
}

pub(crate) fn install_stack(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Stack>(OperationSpec {
        identity: STACK,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        STACK,
        ("stack_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        StackCpuKernel::<0>,
    )?;
    register_cpu_kernel(
        builder,
        STACK,
        ("stack_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        StackCpuKernel::<1>,
    )?;
    register_cpu_kernel(
        builder,
        STACK,
        ("stack_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        StackCpuKernel::<2>,
    )?;
    builder.register_differentiation::<Stack>()
}

impl Tensor {
    /// Stacks tensors of equal shape along a new axis at `dim` (`torch.stack`).
    ///
    /// The inputs are promoted to a common dtype. Unlike [`Tensor::concatenate`], the
    /// output has one more axis than the inputs.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for an empty list or unequal shapes.
    /// [`ErrorKind::Index`] if `dim` is out of range.
    /// [`ErrorKind::Device`] for non-CPU inputs.
    /// [`ErrorKind::Dtype`] for an unsupported common dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let a = Tensor::from_slice(&[1.0_f32, 2.0])?;
    /// let b = Tensor::from_slice(&[3.0_f32, 4.0])?;
    /// let stacked = Tensor::stack(&[&a, &b], 0)?;
    /// assert_eq!(stacked.shape(), &[2, 2]);
    /// assert_eq!(stacked.to_vec::<f32>()?, vec![1.0, 2.0, 3.0, 4.0]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn stack(tensors: &[&Tensor], dim: isize) -> Result<Self, TensorError> {
        let first = tensors
            .first()
            .copied()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "stack expects a non-empty list"))?;
        let dim = wrap_dim(dim, first.rank() + 1)?;
        first.apply_inputs(Stack { dim }, &tensors[1..])
    }
}

mod backward;
#[cfg(test)]
mod tests;
