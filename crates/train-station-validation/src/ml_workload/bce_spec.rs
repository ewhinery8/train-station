//! Binary cross entropy on trainable logits, with caller-owned reductions.
use crate::ValidationError;
use crate::ml_workload::LossReduction;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_BCE: u32 = 7;
pub(super) const UNSTABLE_BCE: u32 = 2097152;

/// Fixed 2-by-4 logits and an unused parameter, trained with momentum SGD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BceSpec {
    pub reduction: LossReduction,
    pub learning_rate: f32,
    /// Reference-only fault: evaluate sigmoid followed by logarithms.
    pub unstable: bool,
}

impl BceSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_BCE,
            OPTIMIZER_SGD,
            UNSTABLE_BCE * u32::from(self.unstable),
            vec![self.reduction as u32, self.learning_rate.to_bits()],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let reduction = match cursor.word()? {
            0 => LossReduction::None,
            1 => LossReduction::Sum,
            2 => LossReduction::Mean,
            _ => return Err(ValidationError::setup("unknown BCE reduction")),
        };
        let learning_rate = cursor.real()?;

        if flags & !UNSTABLE_BCE != 0 || !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(ValidationError::setup("invalid BCE workload settings"));
        }

        Ok(Self {
            reduction,
            learning_rate,
            unstable: flags & UNSTABLE_BCE != 0,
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
        // Two softplus terms, their weighted sum, eight-term reduction, and SGD recurrence.
        let depth = 24;
        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (2, 0));

        for (name, length) in [("logits", 8), ("unused", 2)] {
            builder.push((name, Group::Gradient), (length, depth));
        }
        builder.push(("logits", Group::Activation), (8, 1));
        builder.push(("terms", Group::Output), (8, depth));
        builder.push(
            ("reduced", Group::Output),
            (
                if self.reduction == LossReduction::None {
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
            for (name, length) in [("logits", 8), ("unused", 2)] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
