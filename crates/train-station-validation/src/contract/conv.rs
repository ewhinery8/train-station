//! Versioned convolution attributes shared by correctness and timing workers.
use train_station::{ConvOptions, ConvPadding, Tensor};

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};

/// `(stride[2], padding[2], dilation[2], groups, mode)` as eight LE u64 words.
/// Mode 0: symmetric zero padding, 1: same, 2: valid. Conv1d uses axis zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvWords(pub [u64; 8]);
impl Default for ConvWords {
    fn default() -> Self {
        Self([1, 1, 0, 0, 1, 1, 1, 0])
    }
}

impl ConvWords {
    /// Encodes the eight words as little-endian bytes.
    pub fn encode(self) -> Vec<u8> {
        self.0.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    /// Decodes eight little-endian words, refusing any other length.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let words = bytes.as_chunks::<8>();

        if bytes.len() != 64 {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "convolution requires eight words",
            ));
        }

        let mut output = [0; 8];
        for (dest, &source) in output.iter_mut().zip(words.0) {
            *dest = u64::from_le_bytes(source);
        }

        Ok(Self(output))
    }

    /// Builds the convolution options for `D` spatial axes, refusing out-of-range words.
    pub fn options<const D: usize>(self) -> Result<ConvOptions<D>, ValidationError> {
        let mut stride = [1; D];
        let mut padding = [0; D];
        let mut dilation = [1; D];

        let value = |index: usize| {
            usize::try_from(self.0[index]).map_err(|_| {
                ValidationError::new(
                    ValidationErrorKind::Setup,
                    "convolution word overflows usize",
                )
            })
        };

        for axis in 0..D {
            stride[axis] = value(axis)?;
            padding[axis] = value(2 + axis)?;
            dilation[axis] = value(4 + axis)?;
        }

        Ok(ConvOptions::new()
            .with_stride(stride)
            .with_padding(match self.0[7] {
                0 => ConvPadding::Zeros(padding),
                1 => ConvPadding::Same,
                2 => ConvPadding::Valid,
                _ => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        "unknown padding mode",
                    ));
                }
            })
            .with_dilation(dilation)
            .with_groups(value(6)?))
    }
}

/// Real and complex floating CPU convolution adapter with first-order seeded differentiation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Conv1dValidation;
/// Real and complex floating CPU convolution adapter with two spatial axes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Conv2dValidation;
macro_rules! conv_adapter {
    ($ty:ident,$name:literal,$method:ident,$dimension:literal) => {
        impl ValidationOperation for $ty {
            type Attributes = ConvWords;
            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .reference(concat!("torch.nn.functional.", $name, "@2.14.0"))
                    .shape_grammar("grouped_convolution")
                    .output_arity(1)
                    .dtypes(&["f32", "f64", "f16", "bf16", "c64", "c128"])
                    .devices(CPU)
                    .derivative_order(1)
                    .failure(train_station::operation::FailureBehavior::ContentTotal)
                    .numerics(train_station::operation::Numerics::STRICT)
            }

            fn candidate(
                words: &ConvWords,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                if ![2, 3].contains(&inputs.len()) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        "convolution operand count",
                    ));
                }

                single_output(inputs[0].$method(
                    &inputs[1],
                    inputs.get(2),
                    words.options::<$dimension>()?,
                ))
            }
        }
    };
}
conv_adapter!(Conv1dValidation, "conv1d", conv1d, 1);
conv_adapter!(Conv2dValidation, "conv2d", conv2d, 2);
