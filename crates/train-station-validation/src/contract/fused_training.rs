//! Versioned native/candidate attributes for stateless training primitives.
use train_station::{AttentionOptions, CrossEntropyOptions, LossReduction, Tensor};

use crate::ValidationError;
use crate::contract::{OperationContract, ValidationOperation, single_output};

/// Causal, explicit-scale and grouped-query flags, an F32 dropout probability,
/// mask kind (none/Bool/F32), and exact F64 scale.
///
/// Word 0 low bits: causal is bit 0 and an explicit scale
/// is bit 1. Bit 2 is `enable_gqa`. Bits 3..31 must stay clear. Bits 32..63 are
/// the IEEE-754 binary32 `dropout_p` (zero is p = 0). Existing 24-byte payloads
/// whose first word is 0..=3 therefore still mean dropout 0 and grouped query off.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AttentionWords(pub [u64; 3]);
impl AttentionWords {
    /// Encodes the three words as little-endian bytes.
    pub fn encode(self) -> Vec<u8> {
        self.0.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// Decodes three little-endian words, refusing any other length.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        decode_words(bytes).map(Self)
    }

    /// Sets grouped-query attention without changing dropout or the other flags.
    #[inline]
    pub const fn with_enable_gqa(mut self, enable_gqa: bool) -> Self {
        let low = self.0[0] & 0xffff_ffffu64;
        let high = self.0[0] & !0xffff_ffffu64;
        let flags = (low & !4u64) | ((enable_gqa as u64) << 2);
        self.0[0] = high | flags;
        self
    }

    /// Stores `dropout_p` as binary32 in the high half of word 0.
    #[inline]
    pub const fn with_dropout_p(mut self, dropout_p: f32) -> Self {
        let low = self.0[0] & 0xffff_ffffu64;
        self.0[0] = low | ((dropout_p.to_bits() as u64) << 32);
        self
    }

    /// Builds the attention options, refusing unknown flags or mask kinds.
    pub fn options(self) -> Result<AttentionOptions, ValidationError> {
        let flags = self.0[0] & 0xffff_ffffu64;

        if (flags & !7u64) != 0 || self.0[1] > 2 {
            return Err(ValidationError::setup("attention flags or mask kind"));
        }

        let dropout_p = f64::from(f32::from_bits((self.0[0] >> 32) as u32));

        Ok(AttentionOptions::new()
            .with_causal(flags & 1 != 0)
            .with_scale((flags & 2 != 0).then(|| f64::from_bits(self.0[2])))
            .with_enable_gqa(flags & 4 != 0)
            .with_dropout_p(dropout_p))
    }
}

/// Normalized trailing rank, affine-presence bits, and exact F64 epsilon.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NormalizationWords(pub [u64; 3]);

impl NormalizationWords {
    /// Encodes the three words as little-endian bytes.
    pub fn encode(self) -> Vec<u8> {
        self.0.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// Decodes three little-endian words, refusing any other length.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        decode_words(bytes).map(Self)
    }

    /// The trailing normalized shape. A rank outside the input yields a shape the operation
    /// itself refuses (empty, or one dimension longer than the input), so the refusal is the
    /// operation's own typed error rather than a setup failure.
    fn shape(self, input: &Tensor) -> Result<Vec<usize>, ValidationError> {
        let rank = usize::try_from(self.0[0])
            .map_err(|_| ValidationError::setup("normalized rank overflow"))?;

        Ok(if rank == 0 {
            Vec::new()
        } else if rank > input.rank() {
            [&[1][..], input.shape()].concat()
        } else {
            input.shape()[input.rank() - rank..].to_vec()
        })
    }
}

/// Reduction, ignored index bits and exact F64 label smoothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CrossEntropyWords(pub [u64; 3]);

impl CrossEntropyWords {
    /// Encodes the three words as little-endian bytes.
    pub fn encode(self) -> Vec<u8> {
        self.0.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// Decodes three little-endian words, refusing any other length.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        decode_words(bytes).map(Self)
    }

    /// Builds the cross entropy options, refusing an unknown reduction.
    pub fn options(self) -> Result<CrossEntropyOptions, ValidationError> {
        let reduction = match self.0[0] {
            0 => LossReduction::None,
            1 => LossReduction::Mean,
            2 => LossReduction::Sum,
            _ => return Err(ValidationError::setup("unknown cross entropy reduction")),
        };

        Ok(CrossEntropyOptions::new()
            .with_reduction(reduction)
            .with_ignore_index(self.0[1] as i64)
            .with_label_smoothing(f64::from_bits(self.0[2])))
    }
}

fn decode_words(bytes: &[u8]) -> Result<[u64; 3], ValidationError> {
    let stored: &[u8; 24] = bytes
        .try_into()
        .map_err(|_| ValidationError::setup("training attributes require three words"))?;
    Ok(std::array::from_fn(|index| {
        u64::from_le_bytes(stored[index * 8..index * 8 + 8].try_into().expect("word"))
    }))
}

fn contract(
    name: &'static str,
    reference: &'static str,
    grammar: &'static str,
) -> OperationContract {
    OperationContract::new(name, "1.0.0")
        .reference(reference)
        .shape_grammar(grammar)
        .output_arity(1)
        .dtypes(&["f32"])
        .devices(&["cpu"])
        .derivative_order(1)
        .numerics(train_station::operation::Numerics::STRICT)
}

/// Real floating stateless layer normalization with optional affine tensors.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct LayerNormValidation;
/// Real floating stateless RMS normalization with optional weights.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct RmsNormValidation;
/// Real floating logits and I64 class-index cross-entropy adapter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct CrossEntropyValidation;
/// Real floating scaled attention adapter; floating masks are differentiable operands.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AttentionValidation;

impl ValidationOperation for AttentionValidation {
    type Attributes = AttentionWords;
    fn contract() -> OperationContract {
        contract(
            "scaled_dot_product_attention",
            "torch.nn.functional.scaled_dot_product_attention@2.14.0",
            "attention_broadcast",
        )
        .dtypes(&["f32", "f64", "f16", "bf16", "bool"])
        .failure(train_station::operation::FailureBehavior::ContentTotal)
    }

    fn candidate(
        words: &AttentionWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        if inputs.len() != 3 + usize::from(words.0[1] != 0) {
            return Err(ValidationError::setup("attention operand count"));
        }

        let options = words.options()?;

        // The default method has no mask and the default options; every other call is explicit.
        single_output(if inputs.len() == 3 && options == AttentionOptions::new() {
            inputs[0].scaled_dot_product_attention(&inputs[1], &inputs[2])
        } else {
            inputs[0].scaled_dot_product_attention_with(
                &inputs[1],
                &inputs[2],
                inputs.get(3),
                options,
            )
        })
    }
}

/// F64 attention using the same versioned attributes and native recipe.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AttentionF64Validation;

impl ValidationOperation for AttentionF64Validation {
    type Attributes = AttentionWords;

    fn contract() -> OperationContract {
        contract(
            "scaled_dot_product_attention_f64",
            "torch.nn.functional.scaled_dot_product_attention@2.14.0",
            "attention_broadcast",
        )
        .dtypes(&["f64"])
        .failure(train_station::operation::FailureBehavior::ContentTotal)
    }

    fn candidate(
        words: &AttentionWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        AttentionValidation::candidate(words, inputs)
    }
}

impl ValidationOperation for LayerNormValidation {
    type Attributes = NormalizationWords;
    fn contract() -> OperationContract {
        contract(
            "layer_norm",
            "torch.nn.functional.layer_norm@2.14.0",
            "trailing_normalization",
        )
        .dtypes(&["f32", "f64", "f16", "bf16"])
        .failure(train_station::operation::FailureBehavior::ContentTotal)
    }

    fn candidate(
        words: &NormalizationWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let flags = words.0[1];
        let count = 1 + usize::from(flags & 1 != 0) + usize::from(flags & 2 != 0);

        if flags > 3 || inputs.len() != count {
            return Err(ValidationError::setup("layer norm affine arity"));
        }

        let weight = (flags & 1 != 0).then(|| &inputs[1]);
        let bias = (flags & 2 != 0).then(|| &inputs[1 + usize::from(weight.is_some())]);
        let (shape, epsilon) = (words.shape(&inputs[0])?, f64::from_bits(words.0[2]));

        // The default method has the one epsilon 1e-5; every other epsilon is explicit.
        single_output(if epsilon.to_bits() == 1e-5f64.to_bits() {
            inputs[0].layer_norm(&shape, weight, bias)
        } else {
            inputs[0].layer_norm_eps(&shape, weight, bias, epsilon)
        })
    }
}

impl ValidationOperation for RmsNormValidation {
    type Attributes = NormalizationWords;
    fn contract() -> OperationContract {
        contract(
            "rms_norm",
            "torch.nn.functional.rms_norm@2.14.0",
            "trailing_normalization",
        )
        .dtypes(&["f32", "f64", "f16", "bf16", "c64", "c128"])
        .failure(train_station::operation::FailureBehavior::ContentTotal)
    }

    fn candidate(
        words: &NormalizationWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let weighted = words.0[1] == 1;

        if words.0[1] > 1 || inputs.len() != 1 + usize::from(weighted) {
            return Err(ValidationError::setup("rms norm weight arity"));
        }

        let (shape, epsilon) = (words.shape(&inputs[0])?, f64::from_bits(words.0[2]));
        let weight = weighted.then(|| &inputs[1]);

        let default = if [
            train_station::F64_DTYPE.identity(),
            train_station::C128_DTYPE.identity(),
        ]
        .contains(&inputs[0].dtype().identity())
        {
            f64::EPSILON
        } else {
            f64::from(f32::EPSILON)
        };

        single_output(if epsilon.to_bits() == default.to_bits() {
            inputs[0].rms_norm(&shape, weight)
        } else {
            inputs[0].rms_norm_eps(&shape, weight, epsilon)
        })
    }
}

macro_rules! normalization_f64 {
    ($owner:ident, $base:ident, $name:literal) => {
        #[doc = concat!("F64 `", $name, "` with the dtype-agnostic native recipe.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $owner;

        impl ValidationOperation for $owner {
            type Attributes = NormalizationWords;

            fn contract() -> OperationContract {
                let base = $base::contract();
                contract(
                    $name,
                    base.reference_recipe().expect("normalization recipe"),
                    base.shape_grammar_id(),
                )
                .dtypes(&["f64"])
                .failure(train_station::operation::FailureBehavior::ContentTotal)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                $base::candidate(attributes, inputs)
            }
        }
    };
}

normalization_f64!(
    LayerNormF64Validation,
    LayerNormValidation,
    "layer_norm_f64"
);
normalization_f64!(RmsNormF64Validation, RmsNormValidation, "rms_norm_f64");

impl ValidationOperation for CrossEntropyValidation {
    type Attributes = CrossEntropyWords;
    fn contract() -> OperationContract {
        contract(
            "cross_entropy",
            "torch.nn.functional.cross_entropy@2.14.0",
            "class_index_loss",
        )
        .dtypes(&["f32", "f64", "f16", "bf16", "i64", "u8"])
    }

    fn candidate(
        words: &CrossEntropyWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let options = words.options()?;

        // Form is the operand count and dtypes. The three-word attribute ABI is unchanged.
        match inputs {
            [input, target] => single_output(if options == CrossEntropyOptions::new() {
                input.cross_entropy(target)
            } else {
                input.cross_entropy_with(target, options)
            }),
            [input, target, weight] => {
                single_output(input.cross_entropy_weighted_with(target, weight, options))
            }
            _ => Err(ValidationError::setup(
                "cross entropy requires logits, a target and an optional class weight",
            )),
        }
    }
}

/// F64 class-index loss using the shared attributes and native recipe.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct CrossEntropyF64Validation;

impl ValidationOperation for CrossEntropyF64Validation {
    type Attributes = CrossEntropyWords;

    fn contract() -> OperationContract {
        contract(
            "cross_entropy_f64",
            "torch.nn.functional.cross_entropy@2.14.0",
            "class_index_loss",
        )
        .dtypes(&["f64", "i64", "u8"])
    }

    fn candidate(
        words: &CrossEntropyWords,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        CrossEntropyValidation::candidate(words, inputs)
    }
}
