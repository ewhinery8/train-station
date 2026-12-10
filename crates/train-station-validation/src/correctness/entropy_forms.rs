//! Weight, Byte and probability fixtures for the f32 cross-entropy ledger.
//!
//! Byte indices stay on the class-index oracle. A third operand or a target that shares
//! the logits shape selects the weight and probability formula.

use super::fused_training::Row;
use crate::contract::CrossEntropyWords;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

const WEIGHTS: [f32; 4] = [0.5, 2.0, 1.0, 0.25];

pub(super) fn rows() -> Vec<Row> {
    let weighted = vec![vec![3, 4], vec![3], vec![4]];
    let byte = vec![vec![3, 4], vec![3]];
    let probability = vec![vec![3, 4], vec![3, 4]];
    let both = vec![vec![3, 4], vec![3, 4], vec![4]];

    vec![
        row("form_weight_mean", weighted.clone(), words(1, -100, 0.2)),
        row("form_weight_none", weighted, words(0, -100, 0.0)),
        row("form_byte_smooth", byte, words(1, 255, 0.2)),
        row("form_probability", probability, words(1, -100, 0.2)),
        row("form_probability_weight", both, words(2, -100, 0.0)),
    ]
}

/// Elements of a none-reduction loss: one per row, including a rank-1 vector's single row.
pub(super) fn loss_numel(logits: &[usize]) -> usize {
    if logits.len() <= 1 {
        1
    } else {
        logits[0] * logits[2..].iter().product::<usize>()
    }
}

pub(super) fn fixture(row: &Row) -> Fixture {
    let probability = row.shapes.len() >= 2 && row.shapes[1] == row.shapes[0];
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (ordinal, logical) in row.shapes.iter().enumerate() {
        let count = logical.iter().product::<usize>();
        let (dtype, width, bytes) = operand(row, (ordinal, count, probability));

        let mut stride = width;
        let mut strides = vec![width; logical.len()];
        for axis in (0..logical.len()).rev() {
            strides[axis] = stride;
            stride *= logical[axis] as isize;
        }

        let id = format!("training-{ordinal}");
        bases.push(StorageBase::typed(&id, dtype, (logical.clone(), bytes)));
        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: logical.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: (row.tracking & (1 << ordinal) != 0).then_some(id.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn row(name: &str, shapes: Vec<Vec<usize>>, attributes: Vec<u8>) -> Row {
    Row {
        name: name.into(),
        shapes,
        attributes,
        tracking: 1,
        transposed: false,
        special: 0,
        error: false,
    }
}

fn words(reduction: u64, ignore: i64, smoothing: f64) -> Vec<u8> {
    CrossEntropyWords([reduction, ignore as u64, smoothing.to_bits()]).encode()
}

fn operand(row: &Row, slot: (usize, usize, bool)) -> (&'static str, isize, Vec<u8>) {
    let (ordinal, count, probability) = slot;
    let classes = row.shapes[0][usize::from(row.shapes[0].len() > 1)];

    if ordinal == 1 && row.name.starts_with("form_byte") {
        let bytes = (0..count)
            .map(|position| {
                if position == 1 {
                    255
                } else {
                    (position % classes) as u8
                }
            })
            .collect();
        return ("u8", 1, bytes);
    }

    if ordinal == 1 && !probability {
        let ignored = CrossEntropyWords::decode(&row.attributes).expect("words").0[1] as i64;
        let bytes = (0..count)
            .flat_map(|position| {
                (if position == 1 {
                    ignored
                } else {
                    (position % classes) as i64
                })
                .to_le_bytes()
            })
            .collect();
        return ("i64", 8, bytes);
    }

    let bytes = (0..count)
        .flat_map(|position| value(ordinal, position, probability).to_le_bytes())
        .collect();

    ("f32", 4, bytes)
}

fn value(ordinal: usize, position: usize, probability: bool) -> f32 {
    if ordinal == 2 {
        WEIGHTS[position % WEIGHTS.len()]
    } else if ordinal == 1 && probability {
        (position % 4) as f32 * 0.25
    } else {
        ((position * 7 % 31) as f32 - 15.0) * 0.0625
    }
}
