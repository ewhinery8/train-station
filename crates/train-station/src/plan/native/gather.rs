//! Operand gathering of the native entry: operands that are not packed are copied into stack
//! tiles (row-major runs) or, for large transposed operands, into blocks of the last two axes,
//! before the emitted loop computes them contiguously.
use crate::plan::native::MAX_AXES;

/// Elements gathered and computed per tile: three 4 KiB tiles stay in the L1 cache.
pub(super) const TILE: usize = 1024;
/// A block of the last two axes: 16 rows of 64 elements, the same 1024 elements. Sixteen
/// consecutive F32 rows of a transposed operand share one 64-byte line per column.
pub(super) const BLOCK_ROWS: usize = 16;
pub(super) const BLOCK_COLUMNS: usize = 64;
pub(super) const BLOCK: usize = BLOCK_ROWS * BLOCK_COLUMNS;
/// Smallest output that is blocked. A warm, small transposed operand is cheaper to gather
/// a row at a time (measured in the step record: blocking doubled the cost at 8,192
/// elements and halved it at 65,536).
pub(super) const BLOCK_MIN_ELEMENTS: usize = 32_768;

/// A block of the last two axes: its first row and column and its extent.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) first_row: usize,
    pub(super) first_column: usize,
    pub(super) rows: usize,
    pub(super) columns: usize,
}

/// One input operand: where logical element zero lives and how to step to the others.
pub(super) struct Source<'a> {
    pub(super) origin: *const u8,
    /// Signed byte stride per axis; zero for an expanded axis.
    pub(super) strides: &'a [isize],
    /// Same shape as the output and contiguous: read in place, no gather.
    pub(super) packed: bool,
}

impl Source<'_> {
    /// Makes logical elements `start..start + length` (row-major over `shape`) readable as
    /// one contiguous run: in place when they lie in one unit-stride row, otherwise copied
    /// into `tile`. Returns the address to read from.
    ///
    /// # Safety
    /// `origin` and the strides reach initialized F32 scalars for every element of `shape`,
    /// the range lies inside `shape`, and `tile` holds `length` writable floats.
    pub(super) unsafe fn tile(
        &self,
        (shape, range): (&[usize], std::ops::Range<usize>),
        tile: *mut f32,
    ) -> *const f32 {
        let (start, length) = (range.start, range.len());
        let axes = shape.len();
        let mut coordinates = [0usize; MAX_AXES];
        let mut rest = start;

        for axis in (0..axes).rev() {
            coordinates[axis] = rest % shape[axis];
            rest /= shape[axis];
        }

        let mut offset = 0isize;
        for (&coordinate, &stride) in coordinates[..axes].iter().zip(self.strides) {
            offset = offset.wrapping_add((coordinate as isize).wrapping_mul(stride));
        }

        let last = axes - 1;
        let (inner, step) = (shape[last], self.strides[last]);
        let first = self.origin.wrapping_offset(offset);

        if step == 4 && length <= inner - coordinates[last] {
            return first.cast();
        }

        let mut written = 0;
        while written < length {
            let run = (inner - coordinates[last]).min(length - written);
            let source = self.origin.wrapping_offset(offset);

            // SAFETY: the run stays inside the inner axis, so every stepped address is
            // one the layout reaches; the destination run lies inside the tile.
            unsafe { read_run((source, step), (tile.add(written), run)) };

            written += run;
            coordinates[last] += run;
            offset = offset.wrapping_add(step.wrapping_mul(run as isize));

            if coordinates[last] == inner {
                coordinates[last] = 0;
                offset = offset.wrapping_sub(step.wrapping_mul(inner as isize));

                for axis in (0..last).rev() {
                    coordinates[axis] += 1;
                    offset = offset.wrapping_add(self.strides[axis]);
                    if coordinates[axis] < shape[axis] {
                        break;
                    }

                    offset =
                        offset.wrapping_sub(self.strides[axis].wrapping_mul(shape[axis] as isize));
                    coordinates[axis] = 0;
                }
            }
        }

        tile
    }

    /// Byte offset of logical element `(plane, 0, 0)`, where `plane` indexes the axes before
    /// the last two in row-major order.
    pub(super) fn plane(&self, shape: &[usize], plane: usize) -> isize {
        let leading = shape.len() - 2;
        let mut rest = plane;
        let mut offset = 0isize;

        for axis in (0..leading).rev() {
            offset = offset
                .wrapping_add(((rest % shape[axis]) as isize).wrapping_mul(self.strides[axis]));
            rest /= shape[axis];
        }

        offset
    }

    /// Copies one block of the last two axes of the plane at `plane` into `destination`,
    /// row-major with `block.columns` per row. The loops follow the operand's memory
    /// order: a column-strided operand walks each column down its rows, so the rows of one
    /// column come from the same cache line.
    ///
    /// # Safety
    /// The plane offset and the strides reach initialized F32 scalars for every element of
    /// the block, and `destination` holds `block.rows * block.columns` writable floats.
    pub(super) unsafe fn block(&self, (plane, block): (isize, Block), destination: *mut f32) {
        let axes = self.strides.len();
        let (row_stride, column_stride) = (self.strides[axes - 2], self.strides[axes - 1]);

        let first = plane
            .wrapping_add((block.first_row as isize).wrapping_mul(row_stride))
            .wrapping_add((block.first_column as isize).wrapping_mul(column_stride));
        let origin = self.origin.wrapping_offset(first);

        if column_stride.unsigned_abs() > row_stride.unsigned_abs() {
            for column in 0..block.columns {
                let top = origin.wrapping_offset((column as isize).wrapping_mul(column_stride));
                for row in 0..block.rows {
                    // SAFETY: the signed map reaches an initialized scalar per element.
                    let value = unsafe {
                        top.wrapping_offset((row as isize).wrapping_mul(row_stride))
                            .cast::<f32>()
                            .read_unaligned()
                    };
                    // SAFETY: inside the block.
                    unsafe { destination.add(row * block.columns + column).write(value) };
                }
            }
        } else {
            for row in 0..block.rows {
                let left = origin.wrapping_offset((row as isize).wrapping_mul(row_stride));
                // SAFETY: one row of the block: `columns` elements `column_stride` apart.
                unsafe {
                    read_run(
                        (left, column_stride),
                        (destination.add(row * block.columns), block.columns),
                    );
                }
            }
        }
    }
}

/// Copies `count` elements spaced `stride` bytes apart into a contiguous run.
///
/// # Safety
/// `source + i * stride` reaches an initialized (possibly unaligned) F32 for every
/// `i < count`, and `destination` holds `count` writable floats that do not overlap.
unsafe fn read_run((source, stride): (*const u8, isize), (destination, count): (*mut f32, usize)) {
    if stride == 4 {
        // SAFETY: a byte copy of `count` contiguous floats between distinct buffers.
        unsafe { std::ptr::copy_nonoverlapping(source, destination.cast::<u8>(), count * 4) };
    } else if stride == 0 {
        // SAFETY: one initialized scalar, repeated.
        let value = unsafe { source.cast::<f32>().read_unaligned() };
        for index in 0..count {
            // SAFETY: inside the destination run.
            unsafe { destination.add(index).write(value) };
        }
    } else {
        for index in 0..count {
            // SAFETY: the signed map reaches an initialized scalar per element.
            let value = unsafe {
                source
                    .wrapping_offset((index as isize).wrapping_mul(stride))
                    .cast::<f32>()
                    .read_unaligned()
            };
            // SAFETY: inside the destination run.
            unsafe { destination.add(index).write(value) };
        }
    }
}
