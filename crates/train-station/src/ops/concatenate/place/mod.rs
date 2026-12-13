//! Logical byte placement into packed stack and concatenate outputs.

use crate::kernel::IsaLane;
use crate::layout::Layout;
use crate::ops::concatenate::promotion::Conversion;
use crate::ops::shared::copy_tiles::{CopyPointers, copy_range, copy_row_range};
use crate::ops::shared::index_lines::{Channels, Segments, nonempty_shape, nonempty_strides};

pub(crate) const STACK_INNER_RUNS: &str = "stack-inner-runs-serial";

#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece<'a> {
    pub source: *const u8,
    pub source_layout: &'a Layout,
    pub destination: *mut u8,
    pub destination_layout: &'a Layout,
    pub dim: usize,
    pub start: usize,
    pub width: usize,
    pub conversion: Option<Conversion>,
}

// SAFETY: sources and layouts are immutable throughout the joined launch.
// Each rank writes only its assigned logical range in each destination slice.
unsafe impl Send for Piece<'_> {}
// SAFETY: the same disjoint-write and joined-lifetime contract applies to sharing.
unsafe impl Sync for Piece<'_> {}

/// Place packed Stack runs, returning the number of bulk copies (zero on fallback).
///
/// # Safety
/// As [`place_piece`], with `dim` naming an inserted output axis and `start`
/// the input ordinal. The output shape is the source shape with that axis inserted.
pub(crate) unsafe fn place_stack_piece(
    piece: Piece<'_>,
    range: (usize, usize),
    isa: IsaLane,
) -> usize {
    let (mut position, end) = range;
    if position >= end {
        return 0;
    }
    if piece.conversion.is_some() || !piece.source_layout.is_contiguous() {
        // SAFETY: the general placement preserves the same Stack position map.
        unsafe { place_piece(piece, range, isa) };
        return 0;
    }

    let length = piece.source_layout.shape()[piece.dim..]
        .iter()
        .product::<usize>();
    let count = piece.destination_layout.shape()[piece.dim];
    let mut runs = 0;
    while position < end {
        let row = position / length;
        let column = position % length;
        let elements = (end - position).min(length - column);
        let destination = ((row * count + piece.start) * length + column) * piece.width;
        let source = piece.source_layout.byte_offset() + position * piece.width;

        // SAFETY: nonempty packed source runs are initialized, including the
        // offset. The Stack map gives each (row, input ordinal) a disjoint run
        // in the fresh output; clipped heads/tails stay inside the owned range.
        unsafe {
            std::ptr::copy_nonoverlapping(
                piece.source.add(source),
                piece.destination.add(destination),
                elements * piece.width,
            );
        }
        position += elements;
        runs += 1;
    }
    runs
}

/// Copy a source logical range directly into its destination slice.
///
/// # Safety
/// Source encodings are initialized, destination storage is packed, exclusive
/// for this range, and does not overlap the source. `range` is inside the source.
/// `conversion`, if present, is total and writes `width` bytes per element;
/// otherwise both layouts have the same dtype. `isa` is runtime-gated.
pub(crate) unsafe fn place_piece(piece: Piece<'_>, range: (usize, usize), isa: IsaLane) {
    let (mut position, end) = range;
    if position >= end {
        return;
    }

    let shape = piece.source_layout.shape();
    let block = shape[piece.dim..].iter().product::<usize>();
    let destination_step = piece.destination_layout.byte_strides()[piece.dim] as usize;
    let output_block = piece.destination_layout.shape()[piece.dim] * destination_step;
    let offset = piece.start * destination_step;

    if piece.conversion.is_none() && shape.len() >= 2 && block == shape[shape.len() - 1] {
        // SAFETY: each source row maps to one owned row of the output slice;
        // the join's other pieces occupy only the gaps between these rows.
        unsafe {
            copy_row_range(
                piece.source_layout,
                CopyPointers {
                    source: piece.source,
                    output: piece.destination.add(offset),
                    width: piece.width,
                },
                range,
                (isa, output_block),
            );
        }
        return;
    }

    while position < end {
        let outer = position / block;
        let stop = end.min((outer + 1) * block);
        let output_offset = outer * (output_block - block * piece.width) + offset;

        // SAFETY: the slice maps this block's logical positions to adjacent
        // output elements. Rebasing stays within the destination allocation.
        unsafe {
            if let Some(convert) = piece.conversion {
                convert_range(&piece, (position, stop), (output_offset, convert));
            } else {
                copy_range(
                    piece.source_layout,
                    CopyPointers {
                        source: piece.source,
                        output: piece.destination.add(output_offset),
                        width: piece.width,
                    },
                    (position, stop),
                    isa,
                );
            }
        }

        position = stop;
    }
}

/// # Safety
/// As [`place_piece`], with the range inside one contiguous destination block.
unsafe fn convert_range(piece: &Piece<'_>, range: (usize, usize), conversion: (usize, Conversion)) {
    let (mut position, end) = range;
    let (output_offset, convert) = conversion;
    let layout = piece.source_layout;

    if layout.is_contiguous() {
        // SAFETY: this block is adjacent in both layouts; conversion is bound
        // once for the source and output dtype and needs no intermediate copy.
        unsafe {
            convert(
                piece
                    .source
                    .add(layout.byte_offset() + position * layout.element_stride()),
                piece
                    .destination
                    .add(output_offset + position * piece.width),
                end - position,
            );
        }
        return;
    }

    let mut walk = Segments::<1>::at(
        Channels {
            shape: nonempty_shape(layout.shape()),
            strides: [nonempty_strides(layout.byte_strides())],
            bases: [layout.byte_offset() as isize],
        },
        position,
    );
    let [step] = walk.steps();

    while position < end {
        let run = walk.next(end - position);

        // SAFETY: the walker visits initialized source elements; the total
        // conversion writes only this rank's adjacent output encodings.
        unsafe {
            let source = piece.source.offset(run.offsets[0]);
            let output = piece
                .destination
                .add(output_offset + position * piece.width);
            if step == layout.element_stride() as isize {
                convert(source, output, run.len);
            } else {
                for slot in 0..run.len {
                    convert(
                        source.offset(slot as isize * step),
                        output.add(slot * piece.width),
                        1,
                    );
                }
            }
        }

        position += run.len;
    }
}

#[cfg(test)]
mod tests;
