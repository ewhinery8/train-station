//! Logical-range copies shared by materializers, joins and scatter prefills.
//!
//! Short cache tiles gather source columns and register transposes write output
//! rows, including the row gaps of a join. Packed sources retain bulk byte copies.

use crate::kernel::IsaLane;
use crate::layout::Layout;
use crate::ops::shared::index_lines::{Channels, Segments, nonempty_shape, nonempty_strides};

// Keep the incumbent short source-column working set: page-sized pitches can
// map adjacent columns into the same first-level cache set.
const TILE_ROWS: usize = 4;
const TILE_COLUMNS: usize = 16;

/// Base pointers of a prefill and the element width in bytes (1, 2, 4, 8 or 16). Ranks read the
/// source and write disjoint output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CopyPointers {
    pub source: *const u8,
    pub output: *mut u8,
    pub width: usize,
}

// SAFETY: the launch joins before the operands drop; ranks write disjoint ranges.
unsafe impl Send for CopyPointers {}
// SAFETY: as above.
unsafe impl Sync for CopyPointers {}

/// Copies logical elements `range` of `layout` (read from `pointers.source`)
/// into the packed output at the same logical positions.
///
/// # Safety
///
/// `range` lies inside the layout's elements, every strided address is an
/// initialized element of `width` bytes behind `pointers.source`, and
/// `pointers.output` is a packed buffer of the layout's elements, exclusively
/// owned for `range`. The two do not overlap.
pub(crate) unsafe fn copy_logical_range(
    layout: &Layout,
    pointers: CopyPointers,
    range: (usize, usize),
) {
    // SAFETY: the scalar body has the same range and storage contract.
    unsafe { copy_range(layout, pointers, range, IsaLane::Scalar) };
}

/// Copies a logical range with the selected register-transpose body.
///
/// # Safety
/// As [`copy_logical_range`]; `isa` must be scalar or a runtime-gated SSE2/AVX2 ISA.
// Layout, storage, owned range and instruction set are independent copy inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_range(
    layout: &Layout,
    pointers: CopyPointers,
    range: (usize, usize),
    isa: IsaLane,
) {
    let (start, end) = range;
    if start >= end {
        return;
    }
    let width = pointers.width;
    if layout.is_contiguous() {
        // SAFETY: forwarded from the caller; a packed layout is `end - start`
        // adjacent elements.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointers.source.add(layout.byte_offset() + start * width),
                pointers.output.add(start * width),
                (end - start) * width,
            );
        }
        return;
    }

    // SAFETY: forwarded from the caller.
    unsafe {
        if let Some(grid) = Grid::of(layout) {
            copy_grid(
                (layout, &grid),
                pointers,
                range,
                (isa, grid.columns * width),
            );
        } else {
            copy_walked(layout, pointers, range);
        }
    }
}

/// Copies into rows separated by `schedule.1` bytes, retaining register tiles
/// when a join inserts gaps between source rows.
///
/// # Safety
/// As [`copy_range`], except the output owns the mapped rows rather than a packed
/// buffer. The layout has at least two axes; the row pitch is at least the last
/// source extent times element width.
// Keep layout, storage, ownership and output schedule explicit at the boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_row_range(
    layout: &Layout,
    pointers: CopyPointers,
    range: (usize, usize),
    schedule: (IsaLane, usize),
) {
    if range.0 >= range.1 {
        return;
    }

    // SAFETY: forwarded layout, output-row ownership and runtime ISA contract.
    unsafe {
        if let Some(grid) = Grid::of(layout) {
            copy_grid((layout, &grid), pointers, range, schedule);
        } else {
            copy_walked_rows(layout, pointers, range, schedule.1);
        }
    }
}

/// The last two axes of a layout whose last axis is the sparser of the two.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Grid {
    rows: usize,
    columns: usize,
    row_step: isize,
    column_step: isize,
}

impl Grid {
    fn of(layout: &Layout) -> Option<Self> {
        let rank = layout.rank();
        if rank < 2 {
            return None;
        }

        let (shape, strides) = (layout.shape(), layout.byte_strides());
        let grid = Self {
            rows: shape[rank - 2],
            columns: shape[rank - 1],
            row_step: strides[rank - 2],
            column_step: strides[rank - 1],
        };

        (grid.column_step.unsigned_abs() > grid.row_step.unsigned_abs()
            && grid.rows >= TILE_ROWS
            && grid.columns >= TILE_COLUMNS)
            .then_some(grid)
    }
}

pub(crate) fn has_register_tiles(layout: &Layout) -> bool {
    Grid::of(layout).is_some_and(|grid| grid.row_step == layout.element_stride() as isize)
}

/// Copies `range` as head and tail rows walked in order and full rows in tiles.
///
/// # Safety
/// As [`copy_logical_range`].
// The matrix geometry, storage, owned range and output schedule vary independently.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_grid(
    shape: (&Layout, &Grid),
    pointers: CopyPointers,
    range: (usize, usize),
    schedule: (IsaLane, usize),
) {
    let (isa, output_pitch) = schedule;
    let (layout, grid) = shape;
    let (start, end) = range;
    let matrix = grid.rows * grid.columns;
    let outer_shape = &layout.shape()[..layout.rank() - 2];
    let outer_strides = &layout.byte_strides()[..layout.rank() - 2];
    let mut position = start;
    while position < end {
        let base = position / matrix * matrix;
        let upto = end.min(base + matrix);
        let (low, high) = (position - base, upto - base);
        let (first, last) = (low.div_ceil(grid.columns), high / grid.columns);

        // The byte offset of this matrix: its outer coordinates times the outer strides.
        let mut offset = layout.byte_offset() as isize;
        let mut rest = base / matrix;
        for axis in (0..outer_shape.len()).rev() {
            offset += (rest % outer_shape[axis]) as isize * outer_strides[axis];
            rest /= outer_shape[axis];
        }

        if first >= last {
            // SAFETY: forwarded from the caller.
            unsafe { copy_walked_rows(layout, pointers, (base + low, base + high), output_pitch) };
        } else {
            // SAFETY: forwarded from the caller; the rows `first..last` are whole.
            unsafe {
                copy_walked_rows(
                    layout,
                    pointers,
                    (base + low, base + first * grid.columns),
                    output_pitch,
                );
                copy_tiles(
                    Matrix {
                        grid,
                        offset,
                        base,
                        isa,
                        output_pitch,
                    },
                    pointers,
                    first..last,
                );
                copy_walked_rows(
                    layout,
                    pointers,
                    (base + last * grid.columns, base + high),
                    output_pitch,
                );
            }
        }

        position = upto;
    }
}

/// One matrix of a layout: its grid, the byte offset of its first element and its logical position.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Matrix<'a> {
    grid: &'a Grid,
    offset: isize,
    base: usize,
    isa: IsaLane,
    output_pitch: usize,
}

/// Whole rows `rows` of `matrix`, in tiles.
///
/// # Safety
/// As [`copy_logical_range`].
unsafe fn copy_tiles(matrix: Matrix<'_>, pointers: CopyPointers, rows: std::ops::Range<usize>) {
    // SAFETY: forwarded from the caller for the matching element type.
    unsafe {
        match pointers.width {
            1 => tiles_of::<u8>(&matrix, pointers, rows),
            2 => tiles_of::<u16>(&matrix, pointers, rows),
            4 => tiles_of::<u32>(&matrix, pointers, rows),
            8 => tiles_of::<u64>(&matrix, pointers, rows),
            16 => tiles_of::<u128>(&matrix, pointers, rows),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// # Safety
/// As [`copy_tiles`] for `size_of::<T>() == width`.
unsafe fn tiles_of<T: Copy>(
    matrix: &Matrix<'_>,
    pointers: CopyPointers,
    rows: std::ops::Range<usize>,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the selected ISA was gated at kernel registration and the whole
    // loop stays inside that feature boundary, including its inlined transpose.
    unsafe {
        match matrix.isa {
            IsaLane::Sse => return tiles_sse::<T>(matrix, pointers, rows),
            IsaLane::Avx2 => return tiles_avx2::<T>(matrix, pointers, rows),
            _ => {}
        }
    }

    // SAFETY: the portable body only uses scalar loads and stores.
    unsafe { tiles_body::<T, false>(matrix, pointers, rows) };
}

/// # Safety
/// As [`tiles_of`], with SSE2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn tiles_sse<T: Copy>(
    matrix: &Matrix<'_>,
    pointers: CopyPointers,
    rows: std::ops::Range<usize>,
) {
    // SAFETY: forwarded tile bounds and target feature.
    unsafe { tiles_body::<T, true>(matrix, pointers, rows) };
}

/// # Safety
/// As [`tiles_of`], with AVX2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tiles_avx2<T: Copy>(
    matrix: &Matrix<'_>,
    pointers: CopyPointers,
    rows: std::ops::Range<usize>,
) {
    // SAFETY: forwarded tile bounds; AVX2 includes SSE2. The 128-bit network
    // avoids cross-lane shuffles and compiles with this loop's target features.
    unsafe { tiles_body::<T, true>(matrix, pointers, rows) };
}

/// # Safety
/// As [`tiles_of`], with the matrix's ISA available.
#[inline(always)]
unsafe fn tiles_body<T: Copy, const VECTOR: bool>(
    matrix: &Matrix<'_>,
    pointers: CopyPointers,
    rows: std::ops::Range<usize>,
) {
    let Matrix {
        grid,
        offset,
        base,
        output_pitch,
        ..
    } = *matrix;
    let mut row = rows.start;
    while row < rows.end {
        let row_count = TILE_ROWS.min(rows.end - row);
        let mut column = 0;
        while column < grid.columns {
            let column_count = TILE_COLUMNS.min(grid.columns - column);
            let mut tile_column = 0;
            while tile_column < column_count {
                if row_count == 4
                    && tile_column + 4 <= column_count
                    && grid.row_step == size_of::<T>() as isize
                    && VECTOR
                {
                    let from = offset
                        + row as isize * grid.row_step
                        + (column + tile_column) as isize * grid.column_step;
                    let to = (base / grid.columns + row) * output_pitch
                        + (column + tile_column) * pointers.width;

                    // SAFETY: four complete rows and columns, adjacent source rows,
                    // and a runtime-gated register body. Both pointers may be unaligned.
                    unsafe {
                        crate::ops::copy::transpose_tile::<T>(
                            (pointers.source.offset(from), pointers.output.add(to)),
                            (grid.column_step, output_pitch),
                        );
                    }
                    tile_column += 4;
                    continue;
                }

                let at = column + tile_column;
                let mut from =
                    offset + row as isize * grid.row_step + at as isize * grid.column_step;
                let mut to = (base / grid.columns + row) * output_pitch + at * pointers.width;

                for _ in 0..row_count {
                    // SAFETY: forwarded from the caller; the position is in a whole row.
                    unsafe {
                        pointers.output.add(to).cast::<T>().write_unaligned(
                            pointers.source.offset(from).cast::<T>().read_unaligned(),
                        );
                    }
                    from += grid.row_step;
                    to += output_pitch;
                }
                tile_column += 1;
            }
            column += column_count;
        }
        row += row_count;
    }
}

/// # Safety
/// As [`copy_row_range`].
// The destination pitch is independent of the source layout and owned range.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_walked_rows(
    layout: &Layout,
    pointers: CopyPointers,
    range: (usize, usize),
    pitch: usize,
) {
    let columns = *layout
        .shape()
        .last()
        .expect("row copies have at least two axes");
    let (mut start, end) = range;
    while start < end {
        let row = start / columns;
        let stop = end.min((row + 1) * columns);
        // SAFETY: the rebased pointer maps exactly this logical row into the
        // owned output row; gaps are skipped without being read or written.
        unsafe {
            copy_walked(
                layout,
                CopyPointers {
                    output: pointers
                        .output
                        .add(row * (pitch - columns * pointers.width)),
                    ..pointers
                },
                (start, stop),
            );
        }
        start = stop;
    }
}

/// Copies `range` by walking the layout in logical order.
///
/// # Safety
/// As [`copy_logical_range`].
unsafe fn copy_walked(layout: &Layout, pointers: CopyPointers, range: (usize, usize)) {
    let (start, end) = range;
    let width = pointers.width;

    if start >= end {
        return;
    }

    let mut walk = Segments::<1>::at(
        Channels {
            shape: nonempty_shape(layout.shape()),
            strides: [nonempty_strides(layout.byte_strides())],
            bases: [layout.byte_offset() as isize],
        },
        start,
    );
    let [step] = walk.steps();
    let mut position = start;
    while position < end {
        let run = walk.next(end - position);
        // SAFETY: forwarded from the caller.
        unsafe {
            match width {
                1 => copy_run::<u8>(pointers, (run.offsets[0], step), (position, run.len)),
                2 => copy_run::<u16>(pointers, (run.offsets[0], step), (position, run.len)),
                4 => copy_run::<u32>(pointers, (run.offsets[0], step), (position, run.len)),
                8 => copy_run::<u64>(pointers, (run.offsets[0], step), (position, run.len)),
                16 => copy_run::<u128>(pointers, (run.offsets[0], step), (position, run.len)),
                _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
            }
        }
        position += run.len;
    }
}

/// # Safety
/// As [`copy_logical_range`] for `len` elements from byte offset `at` stepping `step`.
#[inline(always)]
unsafe fn copy_run<T: Copy>(pointers: CopyPointers, from: (isize, isize), to: (usize, usize)) {
    let (mut at, step) = from;
    let (position, len) = to;
    let output = pointers.output.cast::<T>();

    if step == pointers.width as isize {
        // SAFETY: this run consists of adjacent initialized encodings and its
        // destination is a disjoint packed range. Neither base needs alignment.
        unsafe {
            pointers
                .output
                .add(position * pointers.width)
                .copy_from_nonoverlapping(pointers.source.offset(at), len * pointers.width);
        }
        return;
    }

    for slot in 0..len {
        // SAFETY: forwarded from the caller.
        unsafe {
            output
                .add(position + slot)
                .write_unaligned(pointers.source.offset(at).cast::<T>().read_unaligned());
        }
        at += step;
    }
}
