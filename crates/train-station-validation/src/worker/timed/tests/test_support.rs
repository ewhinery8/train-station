//! Shared fixtures and request builders for the detached timing-scope tests.

use crate::worker::{CaseRequest, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(in super::super) fn ticket(fixture: &Fixture) -> TimingTicket {
    let pair = |ordinal: usize| {
        let shape = fixture.tensors()[ordinal].shape();
        let mut dimensions = [1; 3];
        for (axis, &value) in shape.iter().enumerate() {
            dimensions[axis] = value as u32;
        }
        (shape.len() as u8, dimensions)
    };

    TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_tracking(0)
        .with_shape(pair(0), pair(1))
}

pub(in super::super) fn comparison_request(
    operation: &'static str,
    fixture: &Fixture,
) -> CaseRequest {
    CaseRequest::new(
        "half_equality_exact",
        (operation, "1.0.0"),
        (vec![], fixture.encode().unwrap()),
    )
    .with_timing(ticket(fixture))
}

pub(in super::super) fn contiguous(
    name: impl Into<String>,
    base: impl Into<String>,
    (shape, width): (&[usize], isize),
) -> FixtureTensor {
    let mut strides = vec![width; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis] as isize;
    }

    FixtureTensor::new(
        name,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: base.into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    )
}

pub(in super::super) fn controls() -> Vec<Fixture> {
    ordered_controls(false)
}

/// The wide controls where only the second element differs; `swap` exchanges the operand sides so
/// an ordering comparison sees the strictly smaller operand on the left.
pub(in super::super) fn ordered_controls(swap: bool) -> Vec<Fixture> {
    [
        (
            "f64",
            [
                1f64.to_le_bytes(),
                f64::from_bits(1f64.to_bits() + 1).to_le_bytes(),
            ]
            .concat(),
            [1f64.to_le_bytes(), 1f64.to_le_bytes()].concat(),
        ),
        (
            "i64",
            [16777216i64.to_le_bytes(), 16777217i64.to_le_bytes()].concat(),
            [16777216i64.to_le_bytes(), 16777216i64.to_le_bytes()].concat(),
        ),
    ]
    .into_iter()
    .map(|(dtype, left, right)| {
        if swap {
            (dtype, right, left)
        } else {
            (dtype, left, right)
        }
    })
    .map(|(dtype, left, right)| {
        Fixture::new(
            vec![
                StorageBase::typed("left", dtype, (vec![2], left)),
                StorageBase::typed("right", dtype, (vec![2], right)),
            ],
            vec![
                contiguous("left", "left", (&[2], 8)),
                contiguous("right", "right", (&[2], 8)),
            ],
        )
    })
    .collect()
}
