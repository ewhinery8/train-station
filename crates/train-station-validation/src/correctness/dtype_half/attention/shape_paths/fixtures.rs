//! Literal storage words and layouts of the retained N10 native counterexamples.

use super::Boundary;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

const F16: [u16; 11] = [
    0xb800, 0xb600, 0xb400, 0xb000, 0, 0x3000, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00,
];
const BF16: [u16; 11] = [
    0xbf00, 0xbec0, 0xbe80, 0xbe00, 0, 0x3e00, 0x3e80, 0x3ec0, 0x3f00, 0x3f20, 0x3f40,
];

pub(super) fn output_shape(boundary: &Boundary) -> Vec<usize> {
    [boundary.prefix, &[4, 2, 2]].concat()
}

pub(super) fn frozen(boundary: &Boundary) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (slot, name) in ["query", "key", "value"].into_iter().enumerate() {
        let heads = if slot > 0 && boundary.grouped { 2 } else { 4 };
        let rows = if slot == 0 { 2 } else { 3 };
        let shape = [boundary.prefix, &[heads, rows, 2]].concat();
        let count: usize = shape.iter().product();
        let mut storage_shape = shape.clone();
        let mut words = vec![0; count];
        let cycle = if boundary.brain { BF16 } else { F16 };

        if boundary.transpose {
            storage_shape.swap(1, 2);
        }

        for logical in 0..count {
            let destination = if boundary.transpose {
                let column = logical % 2;
                let row = logical / 2 % rows;
                let head = logical / (2 * rows) % heads;
                let batch = logical / (2 * rows * heads);
                ((batch * rows + row) * heads + head) * 2 + column
            } else {
                logical
            };
            words[destination] = cycle[(logical + slot * 3) % 11];
        }

        let mut strides = vec![0; shape.len()];
        let mut stride = 2isize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = stride;
            stride *= storage_shape[axis] as isize;
        }

        if boundary.transpose {
            strides.swap(1, 2);
        }

        bases.push(StorageBase::typed(
            name,
            if boundary.brain { "bf16" } else { "f16" },
            (
                storage_shape,
                words.into_iter().flat_map(u16::to_le_bytes).collect(),
            ),
        ));

        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: Some(format!("leaf-{name}")),
                view_recipe: if boundary.transpose {
                    ViewRecipe::Transpose { dim0: 1, dim1: 2 }
                } else {
                    ViewRecipe::Identity
                },
            },
        ));
    }

    Fixture::new(bases, tensors)
}
