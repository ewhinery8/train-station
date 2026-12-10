//! KL divergence on trainable log_input, with caller-owned reductions.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_KL: u32 = 8;

/// Caller-owned KL reduction; batch mean divides by the first axis, not element count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum KlReduction {
    None,
    Sum,
    Mean,
    BatchMean,
}

/// Native-only counterexamples of the documented zero-target policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum KlFault {
    None,
    LogBeforeMask,
    InputBeforeMask,
    RawNative,
}

/// Fixed 2-by-4 log_input and an unused parameter, trained with momentum SGD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KlSpec {
    pub reduction: KlReduction,
    pub learning_rate: f32,
    pub fault: KlFault,
}

impl KlSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_KL,
            OPTIMIZER_SGD,
            0,
            vec![
                self.reduction as u32,
                self.learning_rate.to_bits(),
                self.fault as u32,
            ],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let reduction = match cursor.word()? {
            0 => KlReduction::None,
            1 => KlReduction::Sum,
            2 => KlReduction::Mean,
            3 => KlReduction::BatchMean,
            _ => return Err(ValidationError::setup("unknown KL reduction")),
        };
        let learning_rate = cursor.real()?;
        let fault = match cursor.word()? {
            0 => KlFault::None,
            1 => KlFault::LogBeforeMask,
            2 => KlFault::InputBeforeMask,
            3 => KlFault::RawNative,
            _ => return Err(ValidationError::setup("unknown KL fault")),
        };

        if flags != 0 || !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(ValidationError::setup("invalid KL workload settings"));
        }

        Ok(Self {
            reduction,
            learning_rate,
            fault,
        })
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let float = |shape| InputSpec {
            element: ElementType::F32,
            shape,
        };

        let mut inputs = vec![float(vec![2, 4]), float(vec![2])];

        for _ in 0..steps {
            inputs.extend([float(vec![2, 4]), float(vec![2, 4]), float(vec![8])]);
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Log, product, seeded eight-element reduction and momentum update.
        let depth = 16;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (2, 0));

        for (name, length) in [("log_input", 8), ("unused", 2)] {
            builder.push((name, Group::Gradient), (length, depth));
        }

        builder.push(("log_input", Group::Activation), (8, 1));
        builder.push(("terms", Group::Output), (8, depth));
        builder.push(
            ("reduced", Group::Output),
            (
                if self.reduction == KlReduction::None {
                    8
                } else {
                    1
                },
                depth,
            ),
        );
        builder.push(("input", Group::InputGradient), (8, depth));
        builder.push(("target", Group::InputGradient), (8, depth));

        for group in [Group::Parameter, Group::Velocity] {
            for (name, length) in [("log_input", 8), ("unused", 2)] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
