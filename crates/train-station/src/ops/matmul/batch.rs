//! Batch axes of a matrix product: operand strides broadcast to the output's batch shape.

use crate::kernel::KernelCall;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::Offsets;

use super::kernels::gemm::Gemm;
use super::kernels::{gemm, gemm::setup::Prefix};

/// One value per batch axis, held inline up to [`INLINE_RANK`] axes.
struct Axes<T> {
    inline: [T; INLINE_RANK],
    heap: Vec<T>,
}

impl<T: Copy> Axes<T> {
    fn filled(rank: usize, value: T) -> Self {
        Self {
            inline: [value; INLINE_RANK],
            heap: if rank > INLINE_RANK {
                vec![value; rank]
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn get(&self, rank: usize) -> &[T] {
        if rank > INLINE_RANK {
            &self.heap
        } else {
            &self.inline[..rank]
        }
    }

    #[inline]
    fn get_mut(&mut self, rank: usize) -> &mut [T] {
        if rank > INLINE_RANK {
            &mut self.heap
        } else {
            &mut self.inline[..rank]
        }
    }
}

/// Byte strides of both operands and the output along the output's batch axes.
///
/// A broadcast operand axis has stride zero, so one walk of the output's batch shape
/// addresses every matrix of every operand.
pub(super) struct BatchAxes {
    rank: usize,
    /// Matrices in the batch.
    pub(super) count: usize,
    shape: Axes<usize>,
    left: Axes<isize>,
    right: Axes<isize>,
    out: Axes<isize>,
}

impl BatchAxes {
    /// The batch axes of the batched product `gemm` over the call's two operands and
    /// first output.
    #[inline]
    pub(super) fn of(gemm: &Gemm, call: &mut KernelCall<'_>) -> Self {
        let rank = gemm.batch_rank;
        debug_assert_ne!(rank, 0);
        let mut axes = Self {
            rank,
            count: 1,
            shape: Axes::filled(rank, 1),
            left: Axes::filled(rank, 0),
            right: Axes::filled(rank, 0),
            out: Axes::filled(rank, 0),
        };

        let out_layout = call.outputs()[0].spec().layout;
        let out_shape = &out_layout.shape()[..rank];
        gemm::setup::fill_prefix(
            Prefix {
                layout: call.inputs()[0].spec().layout,
                prefix_len: gemm.left_prefix,
            },
            axes.left.get_mut(rank),
            out_shape,
        );
        gemm::setup::fill_prefix(
            Prefix {
                layout: call.inputs()[1].spec().layout,
                prefix_len: gemm.right_prefix,
            },
            axes.right.get_mut(rank),
            out_shape,
        );
        axes.out
            .get_mut(rank)
            .copy_from_slice(&out_layout.byte_strides()[..rank]);
        axes.shape.get_mut(rank).copy_from_slice(out_shape);
        axes.count = out_shape.iter().copied().product();

        axes
    }

    #[inline]
    pub(super) fn shape(&self) -> &[usize] {
        self.shape.get(self.rank)
    }

    #[inline]
    pub(super) fn left(&self) -> &[isize] {
        self.left.get(self.rank)
    }

    #[inline]
    pub(super) fn right(&self) -> &[isize] {
        self.right.get(self.rank)
    }

    #[inline]
    pub(super) fn out(&self) -> &[isize] {
        self.out.get(self.rank)
    }

    /// Byte offsets of matrix `index` of the batch in each operand and the output.
    #[inline]
    pub(super) fn offsets(&self, gemm: &Gemm, index: usize) -> Offsets {
        let shape = self.shape();
        Offsets {
            left: gemm::setup::offset_at(gemm.left_off, index, (shape, self.left())),
            right: gemm::setup::offset_at(gemm.right_off, index, (shape, self.right())),
            out: gemm::setup::offset_at(gemm.out_off, index, (shape, self.out())),
        }
    }
}
