//! Stateless packed online attention with invocation-owned normalizers.

use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::{BOOL_DTYPE, F32_DTYPE, Layout, RuntimeBuilder, Tensor, TensorError};

mod backward;
mod classes;
mod dropout;
mod empty;
mod forward;
mod grouped;
mod kernels;
mod masks;
mod options;
mod scores;
mod shape;
mod softmax;
mod stack;
#[cfg(test)]
mod tests;
mod tiles;
mod value_product;

pub use options::AttentionOptions;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum MaskKind {
    None,
    Bool,
    Float,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Attention {
    options: options::PackedOptions,
    mask: MaskKind,
}

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "scaled_dot_product_attention",
    version: "1.0.0",
};
const DTYPES: &[crate::DtypeIdentity] = &[F32_DTYPE.identity(), BOOL_DTYPE.identity()];

impl Operation for Attention {
    const FAILURE: crate::FailureBehavior = crate::FailureBehavior::ContentTotal;
    type Attributes = Self;
    type Output = (Tensor, Tensor);
    #[inline]
    fn attributes(&self) -> &Self {
        self
    }

    fn infer(
        attributes: &Self,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        shape::infer(*attributes, inputs)
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        let mut key = [0u8; 11];
        key[0] = attributes.mask as u8;
        key[1] = attributes.options.causal() as u8 | (attributes.options.grouped() as u8) << 1;
        key[2] = attributes.options.scale().is_some() as u8;

        key[3..].copy_from_slice(
            &attributes
                .options
                .scale()
                .map_or(0, f64::to_bits)
                .to_le_bytes(),
        );

        Some(OperationKey::new(key))
    }
}

impl Differentiation for Attention {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(4), SaveSet::from_bits(2, 2));
    const EDGES: SaveSet = SaveSet::all(4);
    const REQUESTED: Option<RequestedDifferentiation<Self>> = Some(RequestedDifferentiation {
        save: backward::save,
        vjp: backward::requested,
    });
    fn vjp(
        attributes: &Self,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::legacy(*attributes, saved, cotangents)
    }
}

pub(crate) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Attention>(OperationSpec {
        identity: IDENTITY,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: Attention::FAILURE,
        input_arity: Arity::AtLeast(3),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;
    kernels::cpu::install(builder)?;
    builder.register_differentiation::<Attention>()?;
    empty::install(builder)?;
    scores::install(builder)?;
    value_product::install(builder)
}

impl Tensor {
    /// F32/F64/F16/BF16 CPU scaled dot-product attention, without dropout or a mask.
    ///
    /// # Errors
    /// Invalid shapes/dtypes/devices, incompatible owners, or execution failure.
    pub fn scaled_dot_product_attention(
        &self,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<Self, TensorError> {
        self.scaled_dot_product_attention_with(key, value, None, AttentionOptions::new())
    }

    /// Attention with a broadcast Boolean/additive mask and explicit options.
    ///
    /// A true Boolean mask element participates. Float masks are differentiable.
    ///
    /// F32 attention without dropout runs as one fused kernel, grouped-query heads
    /// included. There a query-key pair is excluded where a Boolean mask is false, where a float mask element is exactly
    /// negative infinity, and under causal attention where the key is after the query. An
    /// excluded pair takes no part in its row: no output or gradient the pair cannot
    /// reach depends on what its key, its value or its score hold, NaN and infinities
    /// included. Every other pair follows IEEE 754 arithmetic: a finite float mask
    /// element is added to its score, and a NaN or an infinity that takes part
    /// propagates. A row with no pair taking part, or whose scores are all negative
    /// infinity, is zero, forward and backward. Outputs and gradients publish a zero as
    /// positive zero. The score scale multiplies the query once, as one F32. The fused
    /// kernel also takes an explicit mask together with causal attention; the other
    /// paths below refuse that combination.
    ///
    /// Half inputs keep intermediates and saved probabilities in F32; outputs and
    /// primal gradients round to half once. F64 intermediates remain F64.
    /// Positive dropout always applies, including under `no_grad`. Its explicit
    /// generator replays the dropout recipe's row-major F32 uniform mask; backward
    /// reuses that mask. Nonempty calls reserve one counter per query/key score,
    /// even at p=1; p=0 and the empty branch reserve none. LibTorch's stream differs.
    /// GQA shares each K/V head among a run of query heads: the fused kernel reads the
    /// shared head in place and the other paths repeat it through broadcast views. Nonempty
    /// attention requires positive K/V head counts dividing the query heads (axis -3).
    /// A captured
    /// nonempty branch requires retracing through this method at an empty
    /// value/query boundary, where the mask has no derivative edge.
    ///
    /// # Errors
    /// Invalid shapes/dtypes/devices, incompatible owners, or execution failure.
    // Keep the named PyTorch-class tensor operands explicit in the public API.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_product_attention_with(
        &self,
        key: &Tensor,
        value: &Tensor,
        mask: Option<&Tensor>,
        options: AttentionOptions,
    ) -> Result<Self, TensorError> {
        options.validate()?;

        // The fused kernel reads grouped heads in place (`PackedOptions::grouped`).
        if self.dtype().identity() != F32_DTYPE.identity() || options.dropout_p() > 0.0 {
            return kernels::dtyped::attention(self, (key, value, mask), options);
        }

        if self.rank() >= 2
            && value.rank() >= 2
            && (value.numel() == 0 || self.shape()[self.rank() - 2] == 0)
        {
            empty::validate_boundary(self, (key, value, mask), options)?;
            return self.apply_inputs(empty::EmptyAttention, &[key, value]);
        }

        let operation = Attention {
            options: options.packed(),
            mask: mask.map_or(MaskKind::None, |mask| {
                if mask.dtype().identity() == BOOL_DTYPE.identity() {
                    MaskKind::Bool
                } else {
                    MaskKind::Float
                }
            }),
        };

        let (output, _) = match mask {
            Some(mask) => self.apply_inputs(operation, &[key, value, mask])?,
            None => self.apply_inputs(operation, &[key, value])?,
        };

        Ok(output)
    }
}
