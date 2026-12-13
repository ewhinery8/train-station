//! Private view-chain probe. Matches LibTorch expand, slice and narrow VJPs.

use train_station::{SliceRange, Tensor};

use crate::contract::{CPU, F32};
use crate::contract::{OperationContract, ValidationOperation};
use crate::{ValidationError, ValidationErrorKind};

/// Little-endian u32 words: opcode, then the view arguments.
/// Narrow (opcode 4) encodes dim and start as signed i32 words, followed by length.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ViewWords {
    words: Vec<u32>,
}

impl ViewWords {
    /// Decodes whole little-endian u32 words, refusing empty or ragged input.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let (words, rest) = bytes.as_chunks::<4>();
        if words.is_empty() || !rest.is_empty() {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "view probe attributes must be whole words",
            ));
        }

        let words = words
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();

        Ok(Self { words })
    }

    fn get(&self, index: usize) -> Result<u32, ValidationError> {
        self.words.get(index).copied().ok_or_else(|| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "view probe attributes are truncated",
            )
        })
    }
}

/// Expand, slice, slice-then-transpose, or narrow. Not a public catalog operation.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ViewProbeValidation;

impl ValidationOperation for ViewProbeValidation {
    type Attributes = ViewWords;

    fn contract() -> OperationContract {
        OperationContract::new("view_probe", "1.0.0")
            .reference("torch.expand/slice.backward@2.14.0")
            .output_arity(1)
            .dtypes(F32)
            .devices(CPU)
            .derivative_order(1)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "view probe requires one input",
            ));
        };
        apply(input, attributes).map(|tensor| vec![tensor])
    }
}

fn apply(input: &Tensor, words: &ViewWords) -> Result<Tensor, ValidationError> {
    let fail = |error: train_station::TensorError| {
        ValidationError::new(ValidationErrorKind::Operation, error.to_string())
    };

    match words.get(0)? {
        1 => {
            let rank = words.get(1)? as usize;
            let mut shape = Vec::with_capacity(rank);
            for axis in 0..rank {
                shape.push(words.get(2 + axis)? as usize);
            }

            input.expand(&shape).map_err(fail)
        }
        2 => input
            .slice(
                words.get(1)? as isize,
                SliceRange::new(words.get(2)? as usize, words.get(3)? as usize),
            )
            .map_err(fail),
        3 => {
            let sliced = input
                .slice(
                    words.get(1)? as isize,
                    SliceRange::new(words.get(2)? as usize, words.get(3)? as usize),
                )
                .map_err(fail)?;
            sliced
                .transpose(words.get(4)? as isize, words.get(5)? as isize)
                .map_err(fail)
        }
        4 => input
            .narrow(
                words.get(1)? as i32 as isize,
                i64::from(words.get(2)? as i32),
                words.get(3)? as usize,
            )
            .map_err(fail),
        _ => Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "unknown view probe",
        )),
    }
}
