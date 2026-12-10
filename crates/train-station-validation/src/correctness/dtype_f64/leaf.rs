//! Logical operand values and storage-leaf gradient targets of an F64-matrix fixture.
//!
//! The candidate and LibTorch both report a gradient in the shape of the storage leaf, so a
//! view's logical gradient is scattered onto its storage elements (views that overlap, such
//! as an expanded operand, and tensors that share one leaf add up) before it is scored.

use std::collections::BTreeMap;

use crate::correctness::oracle::{DoubleDouble, SlotTargets, Target, WideOperand};
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError};

fn base_of<'a>(
    fixture: &'a Fixture,
    tensor: &FixtureTensor,
) -> Result<&'a StorageBase, ValidationError> {
    fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .ok_or_else(|| ValidationError::setup("fixture tensor base missing"))
}

fn width_of(base: &StorageBase) -> usize {
    if matches!(base.dtype(), "f64" | "i64") {
        8
    } else if base.dtype() == "u8" {
        1
    } else {
        4
    }
}

/// Storage element index of every logical element of `tensor`, in row-major logical order.
pub(super) fn element_indices(
    tensor: &FixtureTensor,
    width: usize,
) -> Result<Vec<usize>, ValidationError> {
    let shape = tensor.shape();
    let count: usize = shape.iter().product();
    let mut indices = Vec::with_capacity(count);
    let mut coords = vec![0usize; shape.len()];
    for _ in 0..count {
        let mut at = tensor.byte_offset() as isize;
        for (&coord, &stride) in coords.iter().zip(tensor.byte_strides()) {
            at += coord as isize * stride;
        }

        let width = width as isize;
        if at < 0 || at % width != 0 {
            return Err(ValidationError::setup(
                "view element is not a whole storage slot",
            ));
        }

        indices.push((at / width) as usize);

        for axis in (0..shape.len()).rev() {
            coords[axis] += 1;
            if coords[axis] < shape[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }

    Ok(indices)
}

fn storage_value(base: &StorageBase, index: usize) -> Result<f64, ValidationError> {
    let width = width_of(base);
    let bytes = base
        .bytes()
        .get(index * width..(index + 1) * width)
        .ok_or_else(|| ValidationError::setup("view element is outside its storage"))?;

    Ok(if base.dtype() == "u8" {
        f64::from(bytes[0])
    } else if base.dtype() == "i64" {
        i64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| ValidationError::setup("i64 width"))?,
        ) as f64
    } else if width == 8 {
        f64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| ValidationError::setup("f64 width"))?,
        )
    } else {
        f64::from(f32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| ValidationError::setup("f32 width"))?,
        ))
    })
}

/// The logical operands of a fixture, read straight from storage bytes through each view.
pub(in crate::correctness) fn logical_operands(
    fixture: &Fixture,
) -> Result<Vec<WideOperand>, ValidationError> {
    fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let base = base_of(fixture, tensor)?;
            let values = element_indices(tensor, width_of(base))?
                .into_iter()
                .map(|index| storage_value(base, index))
                .collect::<Result<Vec<_>, _>>()?;

            Ok(WideOperand {
                shape: tensor.shape().to_vec(),
                values,
                wide: base.dtype() == "f64",
            })
        })
        .collect()
}

/// Expected storage-leaf gradient of one input: its shape, targets and whether it stores F32.
pub(in crate::correctness) struct LeafTargets {
    pub shape: Vec<usize>,
    pub targets: Vec<Target>,
    pub narrow: bool,
}

/// Combine the targets that land on one storage element. Contributions of an F32 leaf are
/// narrowed first, so their sum runs in F32 (canonical F32 tree depth); an F64 leaf sums in F64.
fn combine(parts: &[Target], narrow: bool) -> Target {
    if let [single] = parts {
        return *single;
    }

    let mut exact = DoubleDouble::zero();
    let mut abs_sum = 0.0f64;
    let (mut depth, mut f32_depth) = (0u64, 0u64);
    for part in parts {
        let Some((value, abs, part_depth, part_f32)) = part.parts() else {
            return *part;
        };
        exact = exact.add(value);
        abs_sum += abs;
        depth = depth.max(part_depth);
        f32_depth = f32_depth.max(part_f32);
    }

    Target::Bounded {
        exact,
        abs_sum,
        depth: depth + train_station::canonical_sum_depth_f64(parts.len()) + 1,
        f32_depth: if narrow {
            f32_depth + train_station::canonical_sum_depth(parts.len()) + 1
        } else {
            0
        },
    }
}

/// Per fixture input, the storage-leaf gradient the oracle expects (`None`: not requested).
pub(in crate::correctness) fn leaf_targets(
    fixture: &Fixture,
    slots: &[SlotTargets],
) -> Result<Vec<Option<LeafTargets>>, ValidationError> {
    if slots.len() != fixture.tensors().len() {
        return Err(ValidationError::setup(
            "gradient targets do not cover every input",
        ));
    }

    let mut by_leaf: BTreeMap<&str, Vec<Vec<Vec<Target>>>> = BTreeMap::new();
    let mut shapes: BTreeMap<&str, (Vec<usize>, bool)> = BTreeMap::new();
    for (tensor, slot) in fixture.tensors().iter().zip(slots) {
        let Some(leaf) = tensor.leaf_id() else {
            continue;
        };

        let base = base_of(fixture, tensor)?;
        let elements: usize = base.shape().iter().product();
        let landed = by_leaf.entry(leaf).or_insert_with(|| vec![Vec::new(); 1]);

        if landed[0].is_empty() {
            landed[0] = vec![Vec::new(); elements];
        }

        shapes.insert(leaf, (base.shape().to_vec(), base.dtype() != "f64"));
        for (index, target) in element_indices(tensor, width_of(base))?
            .into_iter()
            .zip(&slot.targets)
        {
            landed[0][index].push(*target);
        }
    }

    fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let Some(leaf) = tensor.leaf_id() else {
                return Ok(None);
            };

            let landed = &by_leaf[leaf][0];
            let (shape, narrow) = shapes[leaf].clone();
            let targets = landed
                .iter()
                .map(|parts| {
                    if parts.is_empty() {
                        Target::Bits(0.0f64.to_bits())
                    } else {
                        combine(parts, narrow)
                    }
                })
                .collect();

            Ok(Some(LeafTargets {
                shape,
                targets,
                narrow,
            }))
        })
        .collect()
}
