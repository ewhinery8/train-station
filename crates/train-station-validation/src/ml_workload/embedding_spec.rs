//! Exact integer labels and application-owned embedding masks.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_EMBEDDING: u32 = 9;

/// Native-only counterexamples for masks, repeated counts and one-hot positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum EmbeddingFault {
    None,
    OmitMask,
    NormalizeFrequency,
    ShiftOneHot,
}

/// A 5-by-3 table selected by a 2-by-3 I64 label tensor, trained with momentum SGD.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct EmbeddingSpec {
    pub one_hot_product: bool,
    pub masked: bool,
    pub fault: EmbeddingFault,
}

impl EmbeddingSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_EMBEDDING,
            OPTIMIZER_SGD,
            0,
            vec![
                u32::from(self.one_hot_product),
                u32::from(self.masked),
                self.fault as u32,
            ],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let product = cursor.word()?;
        let masked = cursor.word()?;
        let fault = match cursor.word()? {
            0 => EmbeddingFault::None,
            1 => EmbeddingFault::OmitMask,
            2 => EmbeddingFault::NormalizeFrequency,
            3 => EmbeddingFault::ShiftOneHot,
            _ => return Err(ValidationError::setup("unknown embedding fault")),
        };

        if flags != 0 || product > 1 || masked > 1 {
            return Err(ValidationError::setup(
                "invalid embedding workload settings",
            ));
        }

        Ok(Self {
            one_hot_product: product != 0,
            masked: masked != 0,
            fault,
        })
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let input = |element, shape| InputSpec { element, shape };
        let mut inputs = vec![
            input(ElementType::F32, vec![5, 3]),
            input(ElementType::F32, vec![2]),
        ];

        for _ in 0..steps {
            inputs.extend([
                input(ElementType::I64, vec![2, 3]),
                input(ElementType::Bool, vec![2, 3, 1]),
                input(ElementType::F32, vec![2, 3, 3]),
            ]);
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Six repeated selections, three product terms and the seeded 18-term sum.
        let depth = 32;
        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (2, 0));
        builder.push(("table", Group::Gradient), (15, depth));
        builder.push(("unused", Group::Gradient), (2, depth));
        builder.push(("one_hot", Group::Flags), (30, 0));

        for name in ["lookup", "product", "masked"] {
            builder.push((name, Group::Output), (18, depth));
        }

        for group in [Group::Parameter, Group::Velocity] {
            builder.push(("table", group), (15, depth));
            builder.push(("unused", group), (2, depth));
        }
    }
}
