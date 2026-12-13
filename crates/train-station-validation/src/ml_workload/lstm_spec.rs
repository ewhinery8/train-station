//! Four shared-parameter LSTM steps, with an optional middle detach.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_LSTM: u32 = 13;

/// Native-only history and gate-order faults for checker sensitivity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum LstmFault {
    None,
    OmitDetach,
    ExtraDetach,
    SwapInputForget,
    HiddenOnlyDetach,
    CellOnlyDetach,
}

/// Two samples, two input/hidden features and momentum SGD.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LstmSpec {
    pub truncated: bool,
    pub fault: LstmFault,
    /// Independent native LSTMCell control; candidate sessions reject it.
    pub native_cell: bool,
}

impl LstmSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_LSTM,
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
            _ => return Err(ValidationError::setup("invalid LSTM history mode")),
        };

        let fault = match cursor.word()? {
            0 => LstmFault::None,
            1 => LstmFault::OmitDetach,
            2 => LstmFault::ExtraDetach,
            3 => LstmFault::SwapInputForget,
            4 => LstmFault::HiddenOnlyDetach,
            5 => LstmFault::CellOnlyDetach,
            _ => return Err(ValidationError::setup("unknown LSTM history fault")),
        };

        let native_cell = match cursor.word()? {
            0 => false,
            1 if fault == LstmFault::None => true,
            _ => return Err(ValidationError::setup("invalid native LSTMCell control")),
        };

        if flags != 0 {
            return Err(ValidationError::setup("invalid LSTM flags"));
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

        let mut inputs = vec![input(vec![8, 2]), input(vec![8, 2]), input(vec![8])];

        for _ in 0..steps {
            // Initial hidden/cell states, four inputs, and final hidden/cell cotangents.
            inputs.extend((0..8).map(|_| input(vec![2, 2])));
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        // Four length-two contractions/gate recurrences, reverse/shared sums and seeded loss.
        let depth = 4 * (2 * 2 + 10) + 8 + 8;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (3, 0));

        for (name, length) in [("input_weight", 16), ("hidden_weight", 16), ("bias", 8)] {
            builder.push((name, Group::Gradient), (length, depth));
        }

        for name in [
            "hidden1", "cell1", "hidden2", "cell2", "hidden3", "cell3", "hidden4", "cell4",
        ] {
            builder.push((name, Group::Output), (4, depth));
        }

        builder.push(("input_flags", Group::Flags), (6, 0));

        for name in [
            "initial_hidden",
            "initial_cell",
            "input1",
            "input2",
            "input3",
            "input4",
        ] {
            builder.push((name, Group::InputGradient), (4, depth));
        }

        for group in [Group::Parameter, Group::Velocity] {
            for (name, length) in [("input_weight", 16), ("hidden_weight", 16), ("bias", 8)] {
                builder.push((name, group), (length, depth));
            }
        }
    }
}
