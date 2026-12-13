//! Stateless packed online attention with invocation-owned normalizers.

use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::tensor::Layout;
use crate::{BOOL_DTYPE, F32_DTYPE, RuntimeBuilder, Tensor, TensorError};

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
const DTYPES: &[crate::dtype::DtypeIdentity] = &[F32_DTYPE.identity(), BOOL_DTYPE.identity()];

impl Operation for Attention {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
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
    /// Scaled dot-product attention of `self` (the query) over `key` and `value`, with no
    /// mask, dropout or causal option (`torch.nn.functional.scaled_dot_product_attention`).
    ///
    /// The last two axes are sequence length and feature width; leading axes are batch axes
    /// that broadcast. Defined for F32, F64, F16 and BF16 on the CPU.
    ///
    /// # Errors
    ///
    /// As [`Self::scaled_dot_product_attention_with`].
    pub fn scaled_dot_product_attention(
        &self,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<Self, TensorError> {
        self.scaled_dot_product_attention_with(key, value, None, AttentionOptions::new())
    }

    /// Scaled dot-product attention with an optional mask and explicit [`AttentionOptions`]
    /// (`torch.nn.functional.scaled_dot_product_attention`).
    ///
    /// `mask` broadcasts to the score matrix. A true Boolean element takes part and a false
    /// one is excluded; a float element is added to its score, and exactly negative infinity
    /// excludes the pair. Float masks are differentiable. Causal attention also excludes keys
    /// after the query. An excluded pair takes no part in its row: no output or gradient
    /// depends on what its key, value or score hold, NaN and infinities included. Every other
    /// pair follows IEEE 754 arithmetic. A row with no participating pair, or whose scores
    /// are all negative infinity, is zero in the forward and backward pass, and every zero
    /// result is positive zero.
    ///
    /// Half inputs keep intermediates and saved probabilities in F32 and round outputs and
    /// gradients to half once; F64 intermediates stay F64. A positive dropout probability
    /// always applies, including under `no_grad`; its mask comes from the explicit generator,
    /// does not advance it, and is reused by the backward pass. A nonempty call reserves one
    /// counter per query-key score (even at `p = 1`); `p = 0` and an empty call reserve
    /// none. The stream is not LibTorch's.
    ///
    /// With grouped-query attention (`enable_gqa`), each key/value head serves a run of
    /// consecutive query heads. The head count of the key and value (axis -3) must be
    /// positive and divide the query's. An explicit mask together with causal attention is
    /// accepted for F32 without dropout and refused otherwise.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for an operand of rank below two,
    /// batch axes that do not broadcast, mismatched feature or sequence extents, a head count
    /// that does not divide the query's, `dropout_p` outside `[0, 1]`, or an unsupported
    /// mask and causal combination.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the query, key and value are not one
    /// real floating dtype, or the mask is not Boolean, F32 or the query dtype.
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU operand.
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution) if the operands belong to
    /// different runtimes.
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
