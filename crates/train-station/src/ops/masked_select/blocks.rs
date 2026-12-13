//! The discovery pass of `masked_select`: nonzero mask bytes per block of positions.
//!
//! The mask, broadcast to the common shape, is cut into blocks of [`BLOCK`]
//! row-major positions. The table of per-block counts is all the kernel and the
//! adjoint need to place every selected element: a block's output base is the
//! sum of the counts before it, so ranks work on whole blocks independently.

use std::sync::Arc;

use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments, nonempty_shape, nonempty_strides};
use crate::ops::shared::small::Small;

/// Positions per block. A block count fits `u32`, and one block is a 32 KiB mask stretch.
pub(crate) const BLOCK: usize = 32_768;

/// Selected-element counts per block. A single block is stored inline.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Blocks {
    /// One block, or the lone entry of an empty position set.
    Single(u32),
    /// Two or more blocks, shared by the saved attributes and the dispatch capture.
    Many(Arc<[u32]>),
}

impl Blocks {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Single(count) => std::slice::from_ref(count),
            Self::Many(counts) => counts,
        }
    }

    /// Selected elements in all blocks.
    pub(crate) fn total(&self) -> usize {
        self.as_slice().iter().map(|&count| count as usize).sum()
    }
}

/// Blocks needed for `positions` (one for an empty set).
#[inline]
pub(crate) fn block_count(positions: usize) -> usize {
    positions.div_ceil(BLOCK).max(1)
}

/// Positions of block `block` in a set of `positions`.
#[inline]
pub(crate) fn block_span(block: usize, positions: usize) -> (usize, usize) {
    let start = block * BLOCK;
    (start, (positions - start).min(BLOCK))
}

/// Nonzero bytes among `len` bytes `stride` apart from `base`.
///
/// # Safety
///
/// `base.offset(index * stride)` addresses an initialized byte for each index below `len`.
pub(crate) unsafe fn count_nonzero(base: *const u8, stride: isize, len: usize) -> usize {
    match stride {
        // SAFETY: forwarded from the caller; a unit stride is `len` adjacent bytes.
        1 => count_contiguous(unsafe { std::slice::from_raw_parts(base, len) }),
        // SAFETY: forwarded from the caller.
        0 => len * usize::from(unsafe { base.read() } != 0),
        _ => (0..len)
            // SAFETY: forwarded from the caller.
            .map(|index| usize::from(unsafe { base.offset(index as isize * stride).read() } != 0))
            .sum(),
    }
}

/// Byte accumulators of at most 255 adds keep the loop in vector registers.
fn count_contiguous(bytes: &[u8]) -> usize {
    bytes
        .chunks(255)
        .map(|chunk| {
            let mut sum = 0u8;
            for &byte in chunk {
                sum += u8::from(byte != 0);
            }
            usize::from(sum)
        })
        .sum()
}

/// The per-block counts of a mask broadcast to `shape`: one serial pass.
///
/// `shape` is the common shape and has at least one position per block.
///
/// # Safety
///
/// `base` addresses the mask's initialized bytes for `layout`.
pub(crate) unsafe fn discover_blocks(layout: &Layout, shape: &[usize], base: *const u8) -> Blocks {
    let positions: usize = shape.iter().product();
    if positions == 0 {
        return Blocks::Single(0);
    }

    let mut strides = Small::<isize, INLINE_RANK>::filled(shape.len(), 0);
    fill_input_strides(layout, shape, strides.as_mut_slice());
    let mut walk = Segments::<1>::at(
        Channels {
            shape: nonempty_shape(shape),
            strides: [nonempty_strides(strides.as_slice())],
            bases: [layout.byte_offset() as isize],
        },
        0,
    );
    let [step] = walk.steps();

    let mut count_block = |block: usize| {
        let mut left = block_span(block, positions).1;
        let mut count = 0usize;

        while left > 0 {
            let run = walk.next(left);
            left -= run.len;
            // SAFETY: forwarded from the caller.
            count += unsafe { count_nonzero(base.offset(run.offsets[0]), step, run.len) };
        }

        count as u32
    };

    let blocks = block_count(positions);
    if blocks == 1 {
        return Blocks::Single(count_block(0));
    }
    Blocks::Many((0..blocks).map(count_block).collect())
}
