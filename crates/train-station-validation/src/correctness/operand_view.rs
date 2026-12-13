//! The view model shared by the integer matrix, the F64 matrix and the gather/mask seed
//! fixtures: how an operand's logical elements sit in its storage, and the strided layout and
//! view recipe that read them back.

use crate::{FixtureTensor, TensorIdentity, TensorLayout, ViewRecipe};

/// How an operand is read from its storage.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::correctness) enum Read {
    Identity,
    /// Storage is `[cols, rows]`; the view is its transpose `[rows, cols]`.
    Transposed,
    /// Two logical axes are exchanged in storage, then exchanged back by the view.
    TransposedAxes(usize, usize),
    /// Storage holds `pad` filler slices on axis zero; the view is the rest.
    Offset(usize),
    /// Storage has the operand's own shape; the view is expanded to this shape.
    Expanded(Vec<usize>),
}

impl Read {
    /// Logical shape of the view of an operand whose own shape is `shape`.
    pub(in crate::correctness) fn view_shape(&self, shape: &[usize]) -> Vec<usize> {
        match self {
            Self::Expanded(target) => target.clone(),
            _ => shape.to_vec(),
        }
    }

    /// Shape of the storage behind a view of an operand whose own shape is `shape`.
    pub(in crate::correctness) fn base_shape(&self, shape: &[usize]) -> Vec<usize> {
        match self {
            Self::Transposed => vec![shape[1], shape[0]],
            Self::TransposedAxes(first, second) => {
                let mut base = shape.to_vec();
                base.swap(*first, *second);
                base
            }
            Self::Offset(pad) => {
                let mut base = shape.to_vec();
                base[0] += pad;
                base
            }
            _ => shape.to_vec(),
        }
    }

    /// The elements of the view in row-major order, from the operand's own `elements`.
    pub(in crate::correctness) fn logical<T: Copy>(
        &self,
        shape: &[usize],
        elements: &[T],
    ) -> Vec<T> {
        match self {
            Self::Expanded(target) => (0..target.iter().product::<usize>())
                .map(|index| elements[expanded_source(index, shape, target)])
                .collect(),
            _ => elements.to_vec(),
        }
    }

    /// The logical elements laid out as the storage holds them: transposed, behind `pad`
    /// leading `filler` slices, or as they are.
    pub(in crate::correctness) fn arranged<T: Copy>(
        &self,
        (shape, logical): (&[usize], &[T]),
        filler: T,
    ) -> Vec<T> {
        match self {
            Self::Transposed => {
                let (rows, cols) = (shape[0], shape[1]);
                let mut base = vec![filler; rows * cols];

                for row in 0..rows {
                    for col in 0..cols {
                        base[col * rows + row] = logical[row * cols + col];
                    }
                }

                base
            }
            Self::TransposedAxes(first, second) => {
                let base_shape = self.base_shape(shape);
                let mut base = vec![filler; logical.len()];
                let mut coordinates = vec![0; shape.len()];

                for (index, &value) in logical.iter().enumerate() {
                    let mut remaining = index;
                    for axis in (0..shape.len()).rev() {
                        coordinates[axis] = remaining % shape[axis];
                        remaining /= shape[axis];
                    }

                    coordinates.swap(*first, *second);
                    let destination = coordinates
                        .iter()
                        .zip(&base_shape)
                        .fold(0, |flat, (&coordinate, &extent)| flat * extent + coordinate);
                    base[destination] = value;
                }

                base
            }
            Self::Offset(pad) => {
                let mut base = vec![filler; *pad * shape[1..].iter().product::<usize>()];
                base.extend_from_slice(logical);
                base
            }
            _ => logical.to_vec(),
        }
    }

    /// The tensor that reads an operand of own shape `shape` and element `width` in bytes from
    /// the storage `base_id`; `ids` are its name, that storage and its leaf (if tracked).
    pub(in crate::correctness) fn tensor(
        &self,
        (shape, width): (&[usize], usize),
        (name, base_id, leaf_id): (&str, &str, Option<String>),
    ) -> FixtureTensor {
        let stride = width as isize;
        let (view, strides, offset, recipe) = match self {
            Self::Identity => (
                shape.to_vec(),
                packed_strides(shape, stride),
                0,
                ViewRecipe::Identity,
            ),
            Self::Transposed => (
                shape.to_vec(),
                vec![stride, shape[0] as isize * stride],
                0,
                ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ),
            Self::TransposedAxes(first, second) => {
                let mut strides = packed_strides(&self.base_shape(shape), stride);
                strides.swap(*first, *second);
                (
                    shape.to_vec(),
                    strides,
                    0,
                    ViewRecipe::Transpose {
                        dim0: *first as isize,
                        dim1: *second as isize,
                    },
                )
            }
            Self::Offset(pad) => {
                let strides = packed_strides(shape, stride);
                let offset = pad * strides[0] as usize;
                (
                    shape.to_vec(),
                    strides,
                    offset,
                    ViewRecipe::Slice {
                        dim: 0,
                        start: *pad,
                        end: pad + shape[0],
                    },
                )
            }
            Self::Expanded(target) => {
                let own = packed_strides(shape, stride);
                let lead = target.len() - shape.len();
                let mut strides = vec![0isize; target.len()];

                for axis in 0..shape.len() {
                    if shape[axis] == target[lead + axis] {
                        strides[lead + axis] = own[axis];
                    }
                }

                (
                    target.clone(),
                    strides,
                    0,
                    ViewRecipe::Expand {
                        shape: target.clone(),
                    },
                )
            }
        };

        FixtureTensor::new(
            name,
            TensorLayout {
                shape: view,
                byte_strides: strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: base_id.to_string(),
                leaf_id,
                view_recipe: recipe,
            },
        )
    }
}

/// Row-major byte strides of a packed tensor of `shape` with `width`-byte elements.
pub(in crate::correctness) fn packed_strides(shape: &[usize], width: isize) -> Vec<isize> {
    let mut strides = vec![width; shape.len()];
    let mut acc = width;

    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= isize::try_from(shape[axis]).unwrap_or(0);
    }

    strides
}

/// Source index (in the small tensor) of one element of an expanded view.
fn expanded_source(index: usize, small: &[usize], target: &[usize]) -> usize {
    let mut fmod = index;
    let mut coords = vec![0usize; target.len()];

    for axis in (0..target.len()).rev() {
        let dim = target[axis].max(1);
        coords[axis] = fmod % dim;
        fmod /= dim;
    }

    let lead = target.len() - small.len();
    let mut source = 0usize;
    let mut stride = 1usize;

    for axis in (0..small.len()).rev() {
        let coord = if small[axis] == 1 {
            0
        } else {
            coords[lead + axis]
        };
        source += coord * stride;
        stride *= small[axis].max(1);
    }

    source
}
