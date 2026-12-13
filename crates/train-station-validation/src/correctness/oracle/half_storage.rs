//! Logical half operands and the stored-leaf adjoint of their fixture views.

use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::WideOperand;
use crate::correctness::oracle::training_interval::Interval;
use crate::{Fixture, FixtureTensor};

fn indices(tensor: &FixtureTensor) -> Vec<usize> {
    let count = if tensor.shape().contains(&0) {
        0
    } else {
        tensor.shape().iter().product()
    };

    (0..count)
        .map(|mut index| {
            let mut offset = tensor.byte_offset() as isize;

            for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev() {
                offset += (index % extent) as isize * stride;
                index /= extent;
            }

            offset as usize / 2
        })
        .collect()
}

pub(in crate::correctness) fn logical_operands(fixture: &Fixture, brain: bool) -> Vec<WideOperand> {
    fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let base = fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .expect("half fixture base");

            WideOperand {
                shape: tensor.shape().to_vec(),
                values: indices(tensor)
                    .into_iter()
                    .map(|index| {
                        decode(
                            u16::from_le_bytes(
                                base.bytes()[2 * index..2 * index + 2].try_into().unwrap(),
                            ),
                            brain,
                        )
                    })
                    .collect(),
                wide: false,
            }
        })
        .collect()
}

pub(super) fn gradients(fixture: &Fixture, gradients: &mut [Vec<Interval>], brain: bool) {
    for (tensor, gradient) in fixture.tensors().iter().zip(gradients) {
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .expect("half fixture base");
        let locations = indices(tensor);
        let identity = tensor.shape() == base.shape()
            && locations
                .iter()
                .enumerate()
                .all(|(index, &location)| index == location);

        if identity {
            continue;
        }

        let mut stored = vec![Interval::point(0.0); base.bytes().len() / 2];
        let mut visited = vec![false; stored.len()];

        for (location, value) in locations.into_iter().zip(gradient.iter()) {
            let rounded = Interval {
                lo: decode(encode(value.lo, brain), brain),
                hi: decode(encode(value.hi, brain), brain),
            };

            stored[location] = if visited[location] {
                stored[location].add(rounded).f32()
            } else {
                rounded
            };

            visited[location] = true;
        }

        *gradient = stored;
    }
}
