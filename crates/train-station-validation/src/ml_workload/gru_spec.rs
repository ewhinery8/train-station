//! Four shared-parameter GRU steps, with an optional middle detach.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_GRU: u32 = 12;

/// Native-only history and reset-placement faults for checker sensitivity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum GruFault {
    None,
    OmitDetach,
    ExtraDetach,
    ResetBeforeProjection,
}

/// Two samples, two input/hidden features and momentum SGD.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GruSpec {
    pub truncated: bool,
    pub fault: GruFault,
    /// Independent native GRUCell control; candidate sessions reject it.
    pub native_cell: bool,
}

impl GruSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_GRU,
            OPTIMIZER_SGD,
            0,
            vec![
                u32::from(self.truncated),
                self.fault as u32,
                u32::from(self.native_cell),
            ],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let truncated = match cursor.word()? {
            0 => false,
            1 => true,
            _ => return Err(ValidationError::setup("invalid GRU history mode")),
        };

        let fault = match cursor.word()? {
            0 => GruFault::None,
            1 => GruFault::OmitDetach,
            2 => GruFault::ExtraDetach,
            3 => GruFault::ResetBeforeProjection,
            _ => return Err(ValidationError::setup("unknown GRU history fault")),
        };

        let native_cell = match cursor.word()? {
            0 => false,
            1 if fault == GruFault::None => true,
            _ => return Err(ValidationError::setup("invalid native GRUCell control")),
        };

        if flags != 0 {
            return Err(ValidationError::setup("invalid GRU flags"));
        }

        Ok(Self {
            truncated,
            fault,
            native_cell,
        })
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let input = |shape| InputSpec {
            element: ElementType::F32,
            shape,
        };

        let mut inputs = vec![
            input(vec![6, 2]),
            input(vec![6, 2]),
            input(vec![6]),
            input(vec![6]),
        ];

        for _ in 0..steps {
            // Initial hidden state, four inputs, and the signed final-state cotangent.
            inputs.extend((0..6).map(|_| input(vec![2, 2])));
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Four stages: two length-two contractions, biases, reset/update sigmoid,
        // reset-new tanh and hidden interpolation, plus reverse/shared sums and loss.
        let depth = 4 * (2 * 2 + 10) + 8 + 4;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (4, 0));

        for (name, length) in [
            ("input_weight", 12),
            ("hidden_weight", 12),
            ("input_bias", 6),
            ("hidden_bias", 6),
        ] {
            builder.push((name, Group::Gradient), (length, depth));
        }

        for name in ["hidden1", "hidden2", "hidden3", "hidden4"] {
            builder.push((name, Group::Output), (4, depth));
        }

        builder.push(("input_flags", Group::Flags), (5, 0));
        for name in ["initial", "input1", "input2", "input3", "input4"] {
            builder.push((name, Group::InputGradient), (4, depth));
        }

        for group in [Group::Parameter, Group::Velocity] {
            for (name, length) in [
                ("input_weight", 12),
                ("hidden_weight", 12),
                ("input_bias", 6),
                ("hidden_bias", 6),
            ] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
