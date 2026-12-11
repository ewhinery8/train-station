//! Monomorphized broadcast-reduction maps. Geometry is a const generic.

#![allow(clippy::too_many_arguments)]

use crate::layout::Layout;
use crate::ops::shared::canonical::sum_map::read_broadcast;
use crate::ops::shared::lane_ops::{canonical_mul, canonical_nan};
use crate::ops::shared::lanes::Lanes;

/// Pointwise map. The concrete type is the hot-path specialization.
pub(crate) trait SumMapBody: Copy + Sync {
    fn scalar(self, seed: f32, coords: &[usize], rank: usize) -> f32;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn pack<L: Lanes>(self, seed: L, index: usize) -> L;

    fn row<L: Lanes>(self, seed: L, step: usize, dest: usize) -> L;

    fn at_index(self, seed: f32, index: usize) -> f32;

    fn at_row(self, seed: f32, step: usize, dest: usize) -> f32;

    fn focus(self, dest: usize, per_dest: usize) -> Self;

    /// A destination's value from the canonical sum of its contributions.
    #[inline(always)]
    fn total(self, sum: f32) -> f32 {
        sum
    }

    /// A destination's value from its one contribution, which a same-shape map does not sum.
    #[inline(always)]
    fn single(self, contribution: f32) -> f32 {
        contribution
    }

    /// Pull a later row of this map into cache. Invalid addresses are ignored.
    #[inline(always)]
    fn prefetch_row(self, _step: usize, _dest: usize) {}
}

/// The plain reduction: every contribution is its seed.
#[derive(Clone, Copy)]
pub(crate) struct IdentityBody;

impl SumMapBody for IdentityBody {
    #[inline(always)]
    fn scalar(self, seed: f32, _: &[usize], _: usize) -> f32 {
        seed
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, _: usize, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn at_index(self, seed: f32, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn at_row(self, seed: f32, _: usize, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn focus(self, _: usize, _: usize) -> Self {
        self
    }
}

/// The sum of `-seed`, as `-(sum of seed)`. Lanes start from `+0`, so no partial sum is `-0`
/// and rounding is symmetric: the tree over negated seeds is exactly the negated tree, except
/// that a zero is `+0`. Negating each contribution instead reaches the compiler as
/// `sum + (-seed)`, which it may rewrite as `sum - seed`, whose NaN keeps the seed's sign.
/// Only `+inf` meeting `-inf` differs (the default NaN, negated), where the NaN bits are open.
/// Contributions are the seeds; one negation per destination replaces one per element.
#[derive(Clone, Copy)]
pub(crate) struct NegateBody;

impl SumMapBody for NegateBody {
    #[inline(always)]
    fn scalar(self, seed: f32, _: &[usize], _: usize) -> f32 {
        seed
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, _: usize, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn at_index(self, seed: f32, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn at_row(self, seed: f32, _: usize, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn total(self, sum: f32) -> f32 {
        if sum == 0.0 { 0.0 } else { -sum }
    }

    #[inline(always)]
    fn single(self, contribution: f32) -> f32 {
        -contribution
    }

    #[inline(always)]
    fn focus(self, _: usize, _: usize) -> Self {
        self
    }
}

/// `FactorBody` and `LayoutOp` operation: the seed is multiplied by the factor.
pub(crate) const FACTOR_MULTIPLY: u8 = 0;
/// `FactorBody` and `LayoutOp` operation: the seed is divided by the factor.
pub(crate) const FACTOR_DIVIDE: u8 = 1;

/// `OP` is [`FACTOR_MULTIPLY`] or [`FACTOR_DIVIDE`]. `G` is [`FactorPlace::code`].
#[derive(Clone, Copy)]
pub(crate) struct FactorBody<const OP: u8, const G: u8> {
    ptr: *const f32,
    inner: usize,
}

// SAFETY: the factor pointer is read-only and joined under the owner's lease.
unsafe impl<const OP: u8, const G: u8> Send for FactorBody<OP, G> {}
// SAFETY: workers only read the factor.
unsafe impl<const OP: u8, const G: u8> Sync for FactorBody<OP, G> {}

impl<const OP: u8, const G: u8> FactorBody<OP, G> {
    #[inline]
    pub(crate) const fn new(ptr: *const f32, inner: usize) -> Self {
        Self { ptr, inner }
    }

    #[inline(always)]
    fn binary<L: Lanes>(seed: L, factor: L) -> L {
        if OP == FACTOR_MULTIPLY {
            seed.mul(factor)
        } else {
            seed.div(factor)
        }
    }

    #[inline(always)]
    fn binary_f32(seed: f32, factor: f32) -> f32 {
        if OP == FACTOR_MULTIPLY {
            seed * factor
        } else {
            seed / factor
        }
    }
}

impl<const OP: u8, const G: u8> SumMapBody for FactorBody<OP, G> {
    #[inline(always)]
    fn scalar(self, seed: f32, _: &[usize], _: usize) -> f32 {
        seed
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, index: usize) -> L {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        Self::binary(seed, unsafe { pack_load::<L>(G, self.ptr, index) })
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, step: usize, dest: usize) -> L {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        Self::binary(seed, unsafe {
            row_load::<L>(G, self.ptr, step, dest, self.inner)
        })
    }

    #[inline(always)]
    fn at_index(self, seed: f32, index: usize) -> f32 {
        Self::binary_f32(seed, pack_load_f32(G, self.ptr, index))
    }

    #[inline(always)]
    fn at_row(self, seed: f32, step: usize, dest: usize) -> f32 {
        Self::binary_f32(seed, row_load_f32(G, self.ptr, step, dest, self.inner))
    }

    #[inline(always)]
    fn focus(self, dest: usize, per_dest: usize) -> Self {
        Self {
            ptr: focus_ptr(G, self.ptr, dest, per_dest),
            inner: self.inner,
        }
    }

    #[inline(always)]
    fn prefetch_row(self, step: usize, dest: usize) {
        if G != FactorPlace::RowSame.code() {
            return;
        }

        prefetch_span(self.ptr, step * self.inner + dest, dest, self.inner);
    }
}

/// `DivRightBody` mode: a leading reduction.
pub(crate) const DIV_LEADING: u8 = 0;
/// `DivRightBody` mode: a packed suffix.
pub(crate) const DIV_PACKED: u8 = 1;

/// `MODE` is [`DIV_LEADING`] or [`DIV_PACKED`]. Geometries match [`FactorPlace`].
#[derive(Clone, Copy)]
pub(crate) struct DivRightBody<const MODE: u8, const LEFT: u8, const RIGHT: u8> {
    left: *const f32,
    right: *const f32,
    inner: usize,
}

// SAFETY: both pointers are read-only and joined under the owner's leases.
unsafe impl<const MODE: u8, const LEFT: u8, const RIGHT: u8> Send
    for DivRightBody<MODE, LEFT, RIGHT>
{
}
// SAFETY: workers only read the factors.
unsafe impl<const MODE: u8, const LEFT: u8, const RIGHT: u8> Sync
    for DivRightBody<MODE, LEFT, RIGHT>
{
}

impl<const MODE: u8, const LEFT: u8, const RIGHT: u8> DivRightBody<MODE, LEFT, RIGHT> {
    #[inline]
    pub(crate) const fn new(left: *const f32, right: *const f32, inner: usize) -> Self {
        let _ = MODE;
        Self { left, right, inner }
    }

    #[inline(always)]
    fn apply<L: Lanes>(seed: L, left: L, right: L) -> L {
        negated_product(seed, left.div(right).div(right))
    }

    #[inline(always)]
    fn apply_f32(seed: f32, left: f32, right: f32) -> f32 {
        negated_product_f32(seed, (left / right) / right)
    }
}

impl<const MODE: u8, const LEFT: u8, const RIGHT: u8> SumMapBody
    for DivRightBody<MODE, LEFT, RIGHT>
{
    #[inline(always)]
    fn scalar(self, seed: f32, _: &[usize], _: usize) -> f32 {
        -seed
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, index: usize) -> L {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let left = unsafe { pack_load::<L>(LEFT, self.left, index) };
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let right = unsafe { pack_load::<L>(RIGHT, self.right, index) };

        Self::apply(seed, left, right)
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, step: usize, dest: usize) -> L {
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let left = unsafe { row_load::<L>(LEFT, self.left, step, dest, self.inner) };
        // SAFETY: the address is an aligned, initialized f32 in this reduction.
        let right = unsafe { row_load::<L>(RIGHT, self.right, step, dest, self.inner) };

        Self::apply(seed, left, right)
    }

    #[inline(always)]
    fn prefetch_row(self, step: usize, dest: usize) {
        if LEFT == 0 {
            prefetch_span(self.left, step * self.inner + dest, dest, self.inner);
        }
        if RIGHT == 0 {
            prefetch_at(self.right, step * self.inner + dest);
        }
    }

    #[inline(always)]
    fn at_index(self, seed: f32, index: usize) -> f32 {
        Self::apply_f32(
            seed,
            pack_load_f32(LEFT, self.left, index),
            pack_load_f32(RIGHT, self.right, index),
        )
    }

    #[inline(always)]
    fn at_row(self, seed: f32, step: usize, dest: usize) -> f32 {
        Self::apply_f32(
            seed,
            row_load_f32(LEFT, self.left, step, dest, self.inner),
            row_load_f32(RIGHT, self.right, step, dest, self.inner),
        )
    }

    #[inline(always)]
    fn focus(self, dest: usize, per_dest: usize) -> Self {
        Self {
            left: focus_ptr(LEFT, self.left, dest, per_dest),
            right: focus_ptr(RIGHT, self.right, dest, per_dest),
            inner: self.inner,
        }
    }
}

/// Scalar walk. `OP` is [`FACTOR_MULTIPLY`] or [`FACTOR_DIVIDE`]. No enum match on the element.
#[derive(Clone, Copy)]
pub(crate) struct LayoutOp<'a, const OP: u8> {
    layout: &'a Layout,
    pointer: *const u8,
}

// SAFETY: the factor pointer is read-only and joined under the owner's lease.
unsafe impl<const OP: u8> Send for LayoutOp<'_, OP> {}
// SAFETY: workers only read the factor.
unsafe impl<const OP: u8> Sync for LayoutOp<'_, OP> {}

impl<'a, const OP: u8> LayoutOp<'a, OP> {
    #[inline]
    pub(crate) const fn new(layout: &'a Layout, pointer: *const u8) -> Self {
        Self { layout, pointer }
    }
}

impl<const OP: u8> SumMapBody for LayoutOp<'_, OP> {
    #[inline(always)]
    fn scalar(self, seed: f32, coords: &[usize], rank: usize) -> f32 {
        let factor = read_broadcast(self.pointer, self.layout, coords, rank);

        if OP == FACTOR_MULTIPLY {
            seed * factor
        } else {
            seed / factor
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, _: usize, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn at_index(self, seed: f32, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn at_row(self, seed: f32, _: usize, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn focus(self, _: usize, _: usize) -> Self {
        self
    }
}

/// `(-seed) * slope` with the multiply's canonical NaN: the first NaN of `(-seed, slope)`,
/// quieted, or the default NaN. A bare product reaches the compiler as `-(seed * slope)` inside
/// `sum + product`, which it may rewrite as `sum - seed * slope`, whose NaN keeps the seed's
/// sign. The repaired lanes are a select the rewrite cannot see through; a finite register pays
/// one compare and one branch.
#[inline(always)]
fn negated_product<L: Lanes>(seed: L, slope: L) -> L {
    let negated = seed.neg();
    canonical_nan((negated, slope), negated.mul(slope))
}

/// [`negated_product`] in the scalar register.
#[inline(always)]
fn negated_product_f32(seed: f32, slope: f32) -> f32 {
    canonical_mul(-seed, slope)
}

/// Scalar `(-seed) * ((left / right) / right)`.
#[derive(Clone, Copy)]
pub(crate) struct LayoutRight<'a> {
    left_layout: &'a Layout,
    left: *const u8,
    right_layout: &'a Layout,
    right: *const u8,
}

// SAFETY: both pointers are read-only and joined under the owner's leases.
unsafe impl Send for LayoutRight<'_> {}
// SAFETY: workers only read the factors.
unsafe impl Sync for LayoutRight<'_> {}

impl<'a> LayoutRight<'a> {
    #[inline]
    pub(crate) const fn new(
        left_layout: &'a Layout,
        left: *const u8,
        right_layout: &'a Layout,
        right: *const u8,
    ) -> Self {
        Self {
            left_layout,
            left,
            right_layout,
            right,
        }
    }
}

impl SumMapBody for LayoutRight<'_> {
    #[inline(always)]
    fn scalar(self, seed: f32, coords: &[usize], rank: usize) -> f32 {
        let left = read_broadcast(self.left, self.left_layout, coords, rank);
        let right = read_broadcast(self.right, self.right_layout, coords, rank);

        negated_product_f32(seed, (left / right) / right)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, seed: L, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn row<L: Lanes>(self, seed: L, _: usize, _: usize) -> L {
        seed
    }

    #[inline(always)]
    fn at_index(self, seed: f32, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn at_row(self, seed: f32, _: usize, _: usize) -> f32 {
        seed
    }

    #[inline(always)]
    fn focus(self, _: usize, _: usize) -> Self {
        self
    }
}

#[inline(always)]
fn prefetch_span(ptr: *const f32, index: usize, dest: usize, inner: usize) {
    let mut extra = 0;
    while extra < 64 && dest + extra < inner {
        prefetch_at(ptr, index + extra);
        extra += 16;
    }
}

#[inline(always)]
fn prefetch_at(ptr: *const f32, index: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // SAFETY: PREFETCH ignores an address that is not mapped.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::{_MM_HINT_T1, _mm_prefetch};
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};

            _mm_prefetch(ptr.add(index).cast::<i8>(), _MM_HINT_T1);
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (ptr, index);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::canonical::sum_geom::pack_load;
use crate::ops::shared::canonical::sum_geom::{focus_ptr, pack_load_f32, row_load, row_load_f32};

pub(crate) use crate::ops::shared::canonical::sum_geom::{
    FactorPlace, PlaceGeom, factor_f32, factor_place,
};
