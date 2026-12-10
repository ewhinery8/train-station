//! Regression/cosine losses and selected-parameter penalties on trainable predictions.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD, push_f32};

pub(super) const KIND_REGRESSION: u32 = 6;
pub(super) const RAW_ZERO_BETA: u32 = 1048576;

/// Loss function of a regression workload.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RegressionLoss {
    Mse,
    Mae,
    Huber,
    SmoothL1,
    Cosine,
}

/// Reduction applied to the per-term losses.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LossReduction {
    None,
    Sum,
    Mean,
}

/// Fixed 2-by-3 predictions; penalties select a separate three-element parameter only.
#[derive(Clone, Debug, PartialEq)]
pub struct RegressionSpec {
    pub loss: RegressionLoss,
    pub reduction: LossReduction,
    /// Huber delta, smooth-L1 beta or cosine epsilon.
    pub threshold: f32,
    pub l1: f32,
    pub l2: f32,
    pub learning_rate: f32,
    /// Reference-only fault: bypass Python functional's beta-zero L1 dispatch.
    pub raw_zero_beta: bool,
}

impl RegressionSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        let mut tail = vec![self.loss as u32, self.reduction as u32];
        push_f32(
            &mut tail,
            &[self.threshold, self.l1, self.l2, self.learning_rate],
        );

        (
            KIND_REGRESSION,
            OPTIMIZER_SGD,
            RAW_ZERO_BETA * u32::from(self.raw_zero_beta),
            tail,
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let loss = match cursor.word()? {
            0 => RegressionLoss::Mse,
            1 => RegressionLoss::Mae,
            2 => RegressionLoss::Huber,
            3 => RegressionLoss::SmoothL1,
            4 => RegressionLoss::Cosine,
            _ => return Err(ValidationError::setup("unknown regression loss")),
        };

        let reduction = match cursor.word()? {
            0 => LossReduction::None,
            1 => LossReduction::Sum,
            2 => LossReduction::Mean,
            _ => return Err(ValidationError::setup("unknown loss reduction")),
        };

        let spec = Self {
            loss,
            reduction,
            threshold: cursor.real()?,
            l1: cursor.real()?,
            l2: cursor.real()?,
            learning_rate: cursor.real()?,
            raw_zero_beta: flags & RAW_ZERO_BETA != 0,
        };

        if flags & !RAW_ZERO_BETA != 0
            || (spec.raw_zero_beta && (loss != RegressionLoss::SmoothL1 || spec.threshold != 0.0))
            || !spec.threshold.is_finite()
            || spec.threshold < 0.0
            || (loss == RegressionLoss::Huber && spec.threshold == 0.0)
            || [spec.l1, spec.l2, spec.learning_rate]
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(ValidationError::setup(
                "invalid regression workload settings",
            ));
        }

        Ok(spec)
    }

    /// Returns the number of per-term losses before reduction.
    #[inline]
    pub const fn terms(&self) -> usize {
        if matches!(self.loss, RegressionLoss::Cosine) {
            2
        } else {
            6
        }
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let float = |shape| InputSpec {
            element: ElementType::F32,
            shape,
        };
        let mut inputs = vec![float(vec![2, 3]), float(vec![3]), float(vec![2])];

        for _ in 0..steps {
            inputs.extend([
                float(vec![2, 3]),
                float(vec![2, 3]),
                float(vec![self.terms()]),
            ]);
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Six-element sums, normalization and the seeded reduction, plus pointwise stages.
        let depth = 32;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (3, 0));

        for (name, length) in [("prediction", 6), ("selected", 3), ("excluded", 2)] {
            builder.push((name, Group::Gradient), (length, depth));
        }

        builder.push(("prediction", Group::Activation), (6, 1));
        builder.push(("terms", Group::Output), (self.terms(), depth));
        builder.push(
            ("reduced", Group::Output),
            (
                if self.reduction == LossReduction::None {
                    self.terms()
                } else {
                    1
                },
                depth,
            ),
        );
        builder.push(("input", Group::InputGradient), (6, depth));

        for group in [Group::Parameter, Group::Velocity] {
            for (name, length) in [("prediction", 6), ("selected", 3), ("excluded", 2)] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
