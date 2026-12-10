//! Four shared-parameter vanilla RNN steps, with an optional middle detach.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_RNN: u32 = 11;

/// Native-only changes to the history cut, used to test checker sensitivity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum RnnFault {
    None,
    OmitDetach,
    ExtraDetach,
}

/// Two samples, two input/hidden features and momentum SGD.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RnnSpec {
    pub truncated: bool,
    pub fault: RnnFault,
}

impl RnnSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_RNN,
            OPTIMIZER_SGD,
            0,
            vec![u32::from(self.truncated), self.fault as u32],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let truncated = match cursor.word()? {
            0 => false,
            1 => true,
            _ => return Err(ValidationError::setup("invalid RNN history mode")),
        };

        let fault = match cursor.word()? {
            0 => RnnFault::None,
            1 => RnnFault::OmitDetach,
            2 => RnnFault::ExtraDetach,
            _ => return Err(ValidationError::setup("unknown RNN history fault")),
        };

        if flags != 0 {
            return Err(ValidationError::setup("invalid RNN flags"));
        }

        Ok(Self { truncated, fault })
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let input = |shape| InputSpec {
            element: ElementType::F32,
            shape,
        };

        let mut inputs = vec![input(vec![2, 2]), input(vec![2, 2]), input(vec![2])];

        for _ in 0..steps {
            // Initial hidden state, four inputs, and the signed final-state cotangent.
            inputs.extend((0..6).map(|_| input(vec![2, 2])));
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Four stages: two length-two contractions, bias/add/tanh, then reverse
        // propagation and eight shared parameter contributions, plus the seeded loss.
        let depth = 4 * (2 * 2 + 4) + 8 + 4;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (3, 0));

        for (name, length) in [("input_weight", 4), ("hidden_weight", 4), ("bias", 2)] {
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
            for (name, length) in [("input_weight", 4), ("hidden_weight", 4), ("bias", 2)] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
