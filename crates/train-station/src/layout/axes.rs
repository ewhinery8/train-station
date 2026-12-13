//! In-object axis storage for a layout.

use std::array;

pub(super) const INLINE_RANK: usize = 8;

/// In-object axis storage. `Inline` arrays live in `Layout`, not on the stack.
#[derive(PartialEq, Eq)]
pub(super) enum Axes {
    Inline {
        rank: usize,
        shape: [usize; INLINE_RANK],
        strides: [isize; INLINE_RANK],
    },
    Heap {
        shape: Box<[usize]>,
        strides: Box<[isize]>,
    },
}

impl Clone for Axes {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Inline {
                rank,
                shape,
                strides,
            } => Self::Inline {
                rank: *rank,
                shape: *shape,
                strides: *strides,
            },
            Self::Heap { shape, strides } => Self::Heap {
                shape: shape.clone(),
                strides: strides.clone(),
            },
        }
    }

    /// Inline axes own nothing, so they overwrite an inline target without a temporary.
    #[inline]
    fn clone_from(&mut self, source: &Self) {
        match (self, source) {
            (
                Self::Inline {
                    rank,
                    shape,
                    strides,
                },
                Self::Inline {
                    rank: source_rank,
                    shape: source_shape,
                    strides: source_strides,
                },
            ) => {
                *rank = *source_rank;
                *shape = *source_shape;
                *strides = *source_strides;
            }
            (target, source) => *target = source.clone(),
        }
    }
}

impl Axes {
    #[inline(always)]
    pub(super) fn from_slices(shape: &[usize], strides: &[isize]) -> Self {
        let rank = shape.len();
        if rank <= INLINE_RANK {
            // Each element is a value, zero past the rank, so the arrays are stored
            // straight into the caller's layout instead of copied there from a
            // temporary.
            Self::Inline {
                rank,
                shape: array::from_fn(|index| shape.get(index).copied().unwrap_or(0)),
                strides: array::from_fn(|index| strides.get(index).copied().unwrap_or(0)),
            }
        } else {
            Self::Heap {
                shape: Box::from(shape),
                strides: Box::from(strides),
            }
        }
    }

    #[inline]
    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Self::Inline { rank, shape, .. } => &shape[..*rank],
            Self::Heap { shape, .. } => shape,
        }
    }

    #[inline]
    pub(super) fn strides(&self) -> &[isize] {
        match self {
            Self::Inline { rank, strides, .. } => &strides[..*rank],
            Self::Heap { strides, .. } => strides,
        }
    }
}
