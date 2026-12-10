//! The product a real `linear` call runs.
//!
//! `linear` is `X Wᵀ`, and its outputs are also the transpose of `W Xᵀ`. The weight holds a
//! row's K terms adjacently, so as the left operand of `W Xᵀ` it is read where it lies and
//! only the input is packed; the finished product is then copied out transposed. A call
//! runs the product that moves fewer elements beside its fused multiply-adds, which are
//! the same in both. A few rows need neither product's pack: they run across the weight
//! where it lies, its squares transposed in registers (`crate::kernel::TileFeed::Across`).
//!
//! With one input row `W Xᵀ` is the matrix-vector product `W x`, whose outputs are
//! one-column contractions and therefore the sum tree (`crate::operation::numerics`). That
//! choice follows from the call's extents alone, so no layout, kernel or schedule changes a
//! result bit. With more rows every output is the same ascending-K chain in either product
//! (a fused multiply-add does not order its factors), so the choice there is free to follow
//! the layouts and the host.

use crate::kernel::{TileFeed, WholeShape, across_rows, feed_packs};

use super::column::{Ahead, ColumnRows, rows_scalar};
use super::kernels::gemm::Gemm;
use super::kernels::microkernel::GemmElement;
use super::kernels::pack::pack_bytes;

/// The product a real `linear` call runs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Projection {
    /// `X Wᵀ`: the input's rows are the product's rows.
    Rows,
    /// One input row: `W x`, the weight's rows against the row as the one column.
    Vector,
    /// `W Xᵀ` into a scratch matrix that is copied out transposed with the bias.
    Transposed,
}

/// What decides a call's product: the extents of its `X Wᵀ`, where its operands hold their
/// elements, and the drivers its kernel has. The planner reads these from the signature and
/// the kernel from the call's geometry, and both reach the same product.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Facts {
    /// Whether the call is one product: its leading axes fold into rows.
    pub(crate) one: bool,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) k: usize,
    /// Bytes of one element.
    pub(crate) element: isize,
    /// Bytes between the K terms of an input row.
    pub(crate) input_term: isize,
    /// Bytes between the weight's rows, and between the K terms of one.
    pub(crate) weight: (isize, isize),
    /// Bytes between the bias's elements, when the call has a bias.
    pub(crate) bias: Option<isize>,
    /// Whether the AVX2 whole-product drivers serve the call's kernel on this host.
    pub(crate) whole: bool,
}

impl Facts {
    /// The feed of `W Xᵀ`: the weight read in place, the input packed.
    const SWAPPED: TileFeed = TileFeed::Strided {
        left: false,
        right: true,
    };

    /// The facts of a call whose `X Wᵀ` geometry is `natural`.
    #[inline]
    pub(super) fn of(natural: &Gemm, element: usize, whole: bool) -> Self {
        Self {
            one: natural.batch_rank == 0,
            rows: natural.rows,
            columns: natural.n,
            k: natural.k,
            element: element as isize,
            input_term: natural.left_k,
            weight: (natural.right_n, natural.right_k),
            bias: (!natural.bias.is_null()).then_some(natural.bias_stride),
            whole,
        }
    }

    /// Elements of the scratch matrix a transposed product of these facts writes: one for
    /// each output, and a row that lays the bias out when its elements are not adjacent.
    #[inline]
    pub(crate) const fn transposed_elements(&self) -> usize {
        let outputs = self.rows.saturating_mul(self.columns);
        match self.bias {
            Some(stride) if stride != self.element => outputs.saturating_add(self.columns),
            _ => outputs,
        }
    }

    /// Whether the call holds one input row beside more than one feature.
    #[inline]
    pub(crate) const fn vector(&self) -> bool {
        self.one && self.rows == 1 && self.columns > 1
    }

    /// Whether the whole-product tiles add the call's bias: they load a row of it or
    /// broadcast one element.
    fn tiled_bias(&self) -> bool {
        self.bias
            .is_none_or(|step| step == 0 || step == self.element)
    }

    /// Whether the few rows of each `X Wᵀ` run across the weight where it lies
    /// ([`TileFeed::Across`]): its rows are apart and hold their K terms adjacently.
    fn across(&self) -> bool {
        self.whole
            && self.tiled_bias()
            && self.columns > 1
            && self.rows <= across_rows(self.element.unsigned_abs())
            && self.weight.1 == self.element
            && self.weight.0 != self.element
    }

    /// Whether `W Xᵀ` is the product to run for a call of two or more rows that do not
    /// run across the weight.
    ///
    /// It reads the weight in place when the weight's rows hold their K terms adjacently,
    /// and it runs when it moves fewer elements than `X Wᵀ` does. A weight whose rows are
    /// adjacent instead is already a right operand tiles read in place, and a product too
    /// small to pack keeps the per-tile drivers.
    fn transposes(&self) -> bool {
        self.whole
            && self.one
            && self.rows >= 2
            && !self.across()
            && self.moves_less_transposed()
            && self.weight.1 == self.element
            && self.weight.0 != self.element
            && feed_packs(
                Self::SWAPPED,
                WholeShape {
                    rows: self.columns,
                    columns: self.rows,
                    k: self.k,
                },
                self.element as u32,
            )
    }

    /// Whether `W Xᵀ` moves fewer elements than `X Wᵀ` around the same fused
    /// multiply-adds.
    ///
    /// `X Wᵀ` packs the weight, and the input too when its K terms are apart. `W Xᵀ` packs
    /// the input and copies every output from its scratch matrix. Each product is the
    /// element count of one operand or of the output, so the sums cannot overflow.
    const fn moves_less_transposed(&self) -> bool {
        let input = self.rows * self.k;
        let apart = self.k > 1 && self.input_term != self.element;
        let natural = self.columns * self.k + if apart { input } else { 0 };

        input + self.rows * self.columns < natural
    }

    /// How the operands of `X Wᵀ` reach a tile when the whole-product drivers run it.
    fn rows_feed(&self) -> TileFeed {
        if !self.whole || !self.tiled_bias() || self.columns <= 1 {
            return TileFeed::PerTile;
        }
        if self.across() {
            return TileFeed::Across;
        }

        let left = self.k > 1 && self.input_term != self.element;
        let right = self.weight.0 != self.element;
        if !left && !right {
            return TileFeed::InPlace {
                right_row_bytes: self.weight.1.unsigned_abs() as u64,
            };
        }

        let feed = TileFeed::Strided { left, right };
        let shape = WholeShape {
            rows: self.rows,
            columns: self.columns,
            k: self.k,
        };
        // A product the whole drivers would not pack keeps the per-tile drivers, which
        // read a few rows against a strided weight directly.
        if feed_packs(feed, shape, self.element as u32) {
            feed
        } else {
            TileFeed::PerTile
        }
    }
}

impl Projection {
    /// The product for a call with these facts.
    #[inline]
    pub(crate) fn of(facts: &Facts) -> Self {
        if facts.vector() {
            Self::Vector
        } else if facts.transposes() {
            Self::Transposed
        } else {
            Self::Rows
        }
    }

    /// `(batch, rows, columns, k)` of the product that runs, for a call whose `X Wᵀ` is
    /// `batch` products of the facts' extents.
    #[inline]
    pub(crate) const fn extents(self, batch: usize, facts: &Facts) -> (usize, usize, usize, usize) {
        match self {
            Self::Rows => (batch, facts.rows, facts.columns, facts.k),
            Self::Vector => (1, facts.columns, 1, facts.k),
            Self::Transposed => (1, facts.columns, facts.rows, facts.k),
        }
    }

    /// Bytes of scratch the product that runs holds beside its packs. The schedule declares
    /// them and the kernel checks out exactly as many (`super::transposed`).
    #[inline]
    pub(crate) const fn scratch_bytes(self, facts: &Facts) -> usize {
        match self {
            Self::Rows | Self::Vector => 0,
            Self::Transposed => {
                pack_bytes(facts.transposed_elements(), facts.element.unsigned_abs())
            }
        }
    }

    /// How the operands of the product that runs reach a register tile.
    #[inline]
    pub(crate) fn feed(self, facts: &Facts) -> TileFeed {
        match self {
            Self::Rows => facts.rows_feed(),
            Self::Vector => TileFeed::PerTile,
            Self::Transposed => Facts::SWAPPED,
        }
    }
}

/// The geometry of `W Xᵀ` for a call whose `X Wᵀ` is the one product `natural`: the
/// weight's rows are the product's rows and the input's rows its columns.
///
/// The output keeps its place: with one input row its features are the product's rows,
/// each taking its own bias element. A product of more rows names a scratch output instead
/// (`super::transposed`).
#[inline]
pub(super) fn swapped(natural: &Gemm) -> Gemm {
    Gemm {
        left: natural.right,
        right: natural.left,
        rows: natural.n,
        n: natural.rows,
        left_row: natural.right_n,
        left_k: natural.right_k,
        right_n: natural.left_row,
        right_k: natural.left_k,
        out_row: natural.out_n,
        out_n: natural.out_row,
        left_off: natural.right_off,
        right_off: natural.left_off,
        ..*natural
    }
}

/// The one-column tree of one row against one vector on any byte strides, by the scalar
/// leaf: the fallback of a projection whose bias the vector kernels cannot read.
///
/// # Safety
/// Both operands hold `terms` initialized elements at their strides.
pub(crate) unsafe fn row_tree<T: GemmElement>(
    left: (*const T, isize),
    right: (*const T, isize),
    terms: usize,
) -> T {
    let run = ColumnRows {
        left: left.0,
        left_row: 0,
        left_term: left.1,
        right: right.0,
        right_term: right.1,
        terms,
        ahead: Ahead::None,
    };
    let mut sum = T::ZERO;

    // SAFETY: the caller proved the operands; the sum is one exclusive element.
    unsafe { rows_scalar(&run, &raw mut sum, 1) };
    sum
}
