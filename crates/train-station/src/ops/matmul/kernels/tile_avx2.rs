//! AVX2+FMA register tiles: up to twelve ascending-K FMA chains held in registers.
//!
//! A tile is `ROWS` output rows by `VECTORS` vectors. Each K term costs one load per vector
//! and one broadcast per row, and every lane of every accumulator is one output's chain.
//! The same tile reads live operands and packed panels: only the strides differ.

use super::lanes_avx2::Avx2Lanes;

/// One strip of output rows across a run of columns, for one run of K terms. Strides are in
/// bytes.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct Strip<T> {
    /// The strip's first row at its first K term.
    pub(in crate::ops::matmul) left: *const T,
    pub(in crate::ops::matmul) left_row: isize,
    pub(in crate::ops::matmul) left_term: isize,
    /// The first K row at the strip's first column.
    pub(in crate::ops::matmul) right: *const T,
    pub(in crate::ops::matmul) right_term: isize,
    /// Every K row holds whole vectors for each tile: a packed panel, whose columns past
    /// the strip's are zeros.
    pub(in crate::ops::matmul) padded: bool,
    /// The strip's first row and column.
    pub(in crate::ops::matmul) out: *mut T,
    pub(in crate::ops::matmul) out_row: isize,
    pub(in crate::ops::matmul) columns: usize,
    pub(in crate::ops::matmul) terms: usize,
    /// Chains continue from the output left by the previous K terms.
    pub(in crate::ops::matmul) resume: bool,
    /// These terms end the chains and the element publishes them.
    pub(in crate::ops::matmul) publish: bool,
    /// The bias these terms' finished chains take, from the strip's first column.
    pub(in crate::ops::matmul) bias: BiasRow<T>,
}

/// One bias element per output column, added once to each finished chain.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct BiasRow<T> {
    /// The first column's element, or null when the chains take no bias.
    first: *const T,
    /// Elements between successive columns: one, or zero for one element shared by all.
    step: usize,
}

impl<T> BiasRow<T> {
    /// No bias: chains that are not finished, and products without one.
    pub(in crate::ops::matmul) const NONE: Self = Self {
        first: std::ptr::null(),
        step: 0,
    };

    /// The row at `first` whose successive columns are `step` elements apart.
    #[inline(always)]
    pub(in crate::ops::matmul) const fn new(first: *const T, step: usize) -> Self {
        Self { first, step }
    }

    /// The row from `column` on when `finished`, and no bias otherwise.
    #[inline(always)]
    pub(in crate::ops::matmul) fn from(self, column: usize, finished: bool) -> Self {
        if !finished || self.first.is_null() {
            return Self::NONE;
        }

        Self {
            first: self.first.wrapping_add(column * self.step),
            step: self.step,
        }
    }
}

impl<T: Avx2Lanes> BiasRow<T> {
    /// Whether the chains take no bias.
    #[inline(always)]
    pub(in crate::ops::matmul) fn is_none(self) -> bool {
        self.first.is_null()
    }

    /// The bias of the vector of columns from `column`, or `None` without a bias.
    ///
    /// # Safety
    /// AVX2 is enabled in the caller. The row holds the lanes `mask` selects from `column`,
    /// all of them when it is `None`.
    #[inline(always)]
    pub(in crate::ops::matmul) unsafe fn lanes(
        self,
        column: usize,
        mask: Option<T::Mask>,
    ) -> Option<T::Vector> {
        if self.is_none() {
            return None;
        }

        // SAFETY: the caller enabled the vector features and proved the selected lanes.
        Some(unsafe { self.vector(column, mask) })
    }

    /// The bias of the vector of columns from `column`.
    ///
    /// # Safety
    /// As for [`Self::lanes`], and the row is not [`Self::NONE`].
    #[inline(always)]
    unsafe fn vector(self, column: usize, mask: Option<T::Mask>) -> T::Vector {
        // SAFETY: the caller enabled the vector features and proved the selected lanes.
        unsafe {
            if self.step == 0 {
                T::broadcast(self.first)
            } else {
                load::<T>(self.first.add(column), mask)
            }
        }
    }
}

/// Runs a strip of `height` rows in the widest tiles that keep at most twelve chains.
///
/// # Safety
/// As for [`strip1`]; `height` is `1..=12`, at most six unless the strip is one vector wide
/// and not four when it is wider than two vectors.
#[inline(always)]
pub(in crate::ops::matmul) unsafe fn run_strip<T: Avx2Lanes>(strip: &Strip<T>, height: usize) {
    // SAFETY: the caller proved the strip; the tiles that add a bias run only with one.
    unsafe {
        if strip.bias.is_none() {
            strips::<T, false>(strip, height);
        } else {
            strips::<T, true>(strip, height);
        }
    }
}

/// The strip of `height` rows whose tiles add the strip's bias when `BIASED`.
///
/// A tile that adds no bias is compiled without the code that would: its accumulators
/// stay in registers only while every loop over them is small enough to unroll.
///
/// # Safety
/// As for [`run_strip`]; the strip has a bias when `BIASED`.
#[inline(always)]
unsafe fn strips<T: Avx2Lanes, const BIASED: bool>(strip: &Strip<T>, height: usize) {
    // SAFETY: the caller proved the strip; each arm names its row count.
    unsafe {
        match height {
            1 => strip1::<T, BIASED>(strip),
            2 => strip2::<T, BIASED>(strip),
            3 => strip3::<T, BIASED>(strip),
            4 => strip4::<T, BIASED>(strip),
            5 => strip5::<T, BIASED>(strip),
            6 => strip6::<T, BIASED>(strip),
            7 => strip7::<T, BIASED>(strip),
            8 => strip8::<T, BIASED>(strip),
            9 => strip9::<T, BIASED>(strip),
            10 => strip10::<T, BIASED>(strip),
            11 => strip11::<T, BIASED>(strip),
            _ => strip12::<T, BIASED>(strip),
        }
    }
}

macro_rules! strip {
    ($name:ident, $rows:literal, $widest:literal, [$($vectors:literal),+]) => {
        /// One strip of this many output rows, in tiles of up to the widest vector count.
        ///
        /// # Safety
        /// AVX2 and FMA3 are present. The strip's rows, columns and terms are inside the
        /// operands, its output elements are exclusive, and it has a bias when `BIASED`.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name<T: Avx2Lanes, const BIASED: bool>(strip: &Strip<T>) {
            let mut column = 0usize;

            while column < strip.columns {
                let left = strip.columns - column;
                let vectors = left.div_ceil(T::LANES).min($widest);
                let covered = (vectors * T::LANES).min(left);
                let tail = covered - (vectors - 1) * T::LANES;

                // SAFETY: the tile's columns are inside the strip.
                unsafe {
                    match vectors {
                        $($vectors => {
                            tile::<T, $rows, $vectors, BIASED>(strip, column, tail)
                        })+
                        _ => std::hint::unreachable_unchecked(),
                    }
                }

                column += covered;
            }
        }
    };
}

strip!(strip1, 1, 12, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
strip!(strip2, 2, 6, [1, 2, 3, 4, 5, 6]);
strip!(strip3, 3, 4, [1, 2, 3, 4]);
strip!(strip4, 4, 2, [1, 2]);
strip!(strip5, 5, 2, [1, 2]);
strip!(strip6, 6, 2, [1, 2]);
strip!(strip7, 7, 1, [1]);
strip!(strip8, 8, 1, [1]);
strip!(strip9, 9, 1, [1]);
strip!(strip10, 10, 1, [1]);
strip!(strip11, 11, 1, [1]);
strip!(strip12, 12, 1, [1]);

/// One register tile: `ROWS` output rows by `VECTORS` vectors starting at `column`, with
/// `tail` live lanes in the last vector. Its finished chains take the strip's bias when
/// `BIASED`.
///
/// # Safety
/// AVX2 and FMA3 are enabled in the caller. The tile is inside the strip's operands, its
/// output elements are exclusive, and the strip has a bias when `BIASED`.
#[inline(always)]
unsafe fn tile<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize, const BIASED: bool>(
    strip: &Strip<T>,
    column: usize,
    tail: usize,
) {
    // SAFETY: the caller proved the tile's columns and enabled the vector features.
    unsafe {
        let edge = (tail != T::LANES).then(|| T::head(tail));
        let out = strip.out.add(column);
        let right = strip.right.add(column);
        let mut sums = [[T::zero(); VECTORS]; ROWS];

        if strip.resume {
            for (row, sums) in sums.iter_mut().enumerate() {
                let line = out.byte_offset(row as isize * strip.out_row);
                for (vector, sum) in sums.iter_mut().enumerate() {
                    *sum = load::<T>(line.add(vector * T::LANES), last(vector, VECTORS, edge));
                }
            }
        }

        // A padded right operand is loaded in whole vectors: a mask for its last one
        // would take the register the twelfth accumulator needs, and that accumulator
        // would then pass through memory on every K term. The zeros it loads instead
        // reach only lanes the masked stores leave out.
        let partial = if strip.padded { None } else { edge };
        chains(strip, (right, partial), &mut sums);

        if BIASED && VECTORS <= REGISTER_BIAS {
            let mut bias = [T::zero(); VECTORS];
            for (vector, lanes) in bias.iter_mut().enumerate() {
                *lanes = strip
                    .bias
                    .from(column, true)
                    .vector(vector * T::LANES, last(vector, VECTORS, edge));
            }

            // The accumulators stay in registers: they are only read from here on.
            for (row, sums) in sums.iter().enumerate() {
                let line = out.byte_offset(row as isize * strip.out_row);
                for (vector, &sum) in sums.iter().enumerate() {
                    let value = if strip.publish { T::publish(sum) } else { sum };
                    // One rounding after the finished chain, the same for every row.
                    let value = T::add(value, bias[vector]);
                    match last(vector, VECTORS, edge) {
                        Some(mask) => T::store_head(line.add(vector * T::LANES), mask, value),
                        None => T::store(line.add(vector * T::LANES), value),
                    }
                }
            }

            return;
        }

        for (row, sums) in sums.iter().enumerate() {
            let line = out.byte_offset(row as isize * strip.out_row);
            for (vector, &sum) in sums.iter().enumerate() {
                let value = if strip.publish { T::publish(sum) } else { sum };
                match last(vector, VECTORS, edge) {
                    Some(mask) => T::store_head(line.add(vector * T::LANES), mask, value),
                    None => T::store(line.add(vector * T::LANES), value),
                }
            }
        }

        if BIASED {
            add_bias::<T, ROWS, VECTORS>(strip, column, edge);
        }
    }
}

/// Bias vectors a tile keeps in registers beside its accumulators: sixteen registers hold
/// twelve accumulators, the two operand vectors of the K loop and these. A wider tile
/// adds its bias to the stored tile instead ([`add_bias`]).
const REGISTER_BIAS: usize = 2;

/// Adds the strip's bias to a tile whose finished chains are stored: the same single
/// rounding after each chain, taken from the output while it is still in L1.
///
/// # Safety
/// As for [`tile`] with `BIASED`; the tile's output elements hold its finished chains.
#[inline(always)]
unsafe fn add_bias<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize>(
    strip: &Strip<T>,
    column: usize,
    edge: Option<T::Mask>,
) {
    // SAFETY: the caller proved the tile's output elements and the bias of its columns.
    unsafe {
        let bias = strip.bias.from(column, true);
        let out = strip.out.add(column);

        for vector in 0..VECTORS {
            let mask = last(vector, VECTORS, edge);
            let lanes = bias.vector(vector * T::LANES, mask);

            for row in 0..ROWS {
                let line = out
                    .byte_offset(row as isize * strip.out_row)
                    .add(vector * T::LANES);
                let value = T::add(load::<T>(line, mask), lanes);
                match mask {
                    Some(mask) => T::store_head(line, mask, value),
                    None => T::store(line, value),
                }
            }
        }
    }
}

/// The edge mask when `vector` is the tile's last one.
#[inline(always)]
fn last<M: Copy>(vector: usize, vectors: usize, edge: Option<M>) -> Option<M> {
    if vector + 1 == vectors { edge } else { None }
}

/// # Safety
/// AVX2 is enabled in the caller; the lanes `mask` selects (all when `None`) are readable.
#[inline(always)]
unsafe fn load<T: Avx2Lanes>(source: *const T, mask: Option<T::Mask>) -> T::Vector {
    // SAFETY: the caller proved the selected lanes.
    unsafe {
        match mask {
            Some(mask) => T::load_head(source, mask),
            None => T::load(source),
        }
    }
}

/// The K loop of one tile: every lane of `sums` gains the strip's terms in ascending order.
///
/// # Safety
/// As for [`tile`]; `right.0` is the sweep's first K row at the tile's first column and
/// `right.1` masks the tile's last vector.
#[inline(always)]
unsafe fn chains<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize>(
    strip: &Strip<T>,
    right: (*const T, Option<T::Mask>),
    sums: &mut [[T::Vector; VECTORS]; ROWS],
) {
    // SAFETY: the caller proved the tile; each loop form reads the same operand elements.
    unsafe {
        match right {
            (right, Some(mask)) => masked_terms(strip, (right, mask), sums),
            (right, None) if ROWS <= VECTORS => row_held_terms(strip, right, sums),
            (right, None) => vector_held_terms(strip, right, sums),
        }
    }
}

/// Holds the row broadcasts: each right vector is loaded once and feeds every row.
///
/// # Safety
/// As for [`chains`], with every vector whole.
#[inline(always)]
unsafe fn row_held_terms<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize>(
    strip: &Strip<T>,
    mut right: *const T,
    sums: &mut [[T::Vector; VECTORS]; ROWS],
) {
    let mut left = strip.left;

    // SAFETY: each step reads one term of every strip row and one whole K row of the tile.
    unsafe {
        for _ in 0..strip.terms {
            let mut scales = [T::zero(); ROWS];
            for (row, scale) in scales.iter_mut().enumerate() {
                *scale = T::broadcast(left.byte_offset(row as isize * strip.left_row));
            }

            for vector in 0..VECTORS {
                let lanes = T::load(right.add(vector * T::LANES));
                for (row_sums, &scale) in sums.iter_mut().zip(&scales) {
                    row_sums[vector] = T::fused(scale, lanes, row_sums[vector]);
                }
            }

            left = left.byte_offset(strip.left_term);
            right = right.byte_offset(strip.right_term);
        }
    }
}

/// Holds the right vectors: each row is broadcast once and feeds every vector.
///
/// # Safety
/// As for [`chains`], with every vector whole.
#[inline(always)]
unsafe fn vector_held_terms<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize>(
    strip: &Strip<T>,
    mut right: *const T,
    sums: &mut [[T::Vector; VECTORS]; ROWS],
) {
    let mut left = strip.left;

    // SAFETY: each step reads one term of every strip row and one whole K row of the tile.
    unsafe {
        for _ in 0..strip.terms {
            let mut lanes = [T::zero(); VECTORS];
            for (vector, lanes) in lanes.iter_mut().enumerate() {
                *lanes = T::load(right.add(vector * T::LANES));
            }

            for (row, row_sums) in sums.iter_mut().enumerate() {
                let scale = T::broadcast(left.byte_offset(row as isize * strip.left_row));
                for (sum, &lanes) in row_sums.iter_mut().zip(&lanes) {
                    *sum = T::fused(scale, lanes, *sum);
                }
            }

            left = left.byte_offset(strip.left_term);
            right = right.byte_offset(strip.right_term);
        }
    }
}

/// [`vector_held_terms`] for a tile whose last vector ends at the output's edge: only the
/// masked lanes of that vector are read, so no chain sees a neighbouring element.
///
/// # Safety
/// As for [`chains`]; `right.1` selects the last vector's live lanes.
#[inline(always)]
unsafe fn masked_terms<T: Avx2Lanes, const ROWS: usize, const VECTORS: usize>(
    strip: &Strip<T>,
    right: (*const T, T::Mask),
    sums: &mut [[T::Vector; VECTORS]; ROWS],
) {
    let (mut right, mask) = right;
    let mut left = strip.left;

    // SAFETY: each step reads one term of every strip row and the live lanes of one K row.
    unsafe {
        for _ in 0..strip.terms {
            let mut lanes = [T::zero(); VECTORS];
            for (vector, lanes) in lanes.iter_mut().enumerate().take(VECTORS - 1) {
                *lanes = T::load(right.add(vector * T::LANES));
            }
            lanes[VECTORS - 1] = T::load_head(right.add((VECTORS - 1) * T::LANES), mask);

            for (row, row_sums) in sums.iter_mut().enumerate() {
                let scale = T::broadcast(left.byte_offset(row as isize * strip.left_row));
                for (sum, &lanes) in row_sums.iter_mut().zip(&lanes) {
                    *sum = T::fused(scale, lanes, *sum);
                }
            }

            left = left.byte_offset(strip.left_term);
            right = right.byte_offset(strip.right_term);
        }
    }
}
