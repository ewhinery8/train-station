//! `scale * exp(input - published)` over one reduced row.
//!
//! Packed rows are a contiguous suffix, so the logical index is `row * extent + step`.
//! The multiply stays a separate rounding from the exponential.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::row_walk::logical_index;
use crate::ops::shared::simd::Isa;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::logsumexp::kernels::typed::Exp;
use crate::ops::logsumexp::kernels::typed::{Output, Source, Storage, exponential};

pub(in crate::ops::logsumexp) struct Row<'a, S: Storage> {
    pub(in crate::ops::logsumexp) source: &'a Source<'a, S>,
    pub(in crate::ops::logsumexp) destination: &'a Output<S>,
    pub(in crate::ops::logsumexp) shape: &'a [usize],
    pub(in crate::ops::logsumexp) reduced: &'a [usize],
    pub(in crate::ops::logsumexp) kept: &'a [usize],
    pub(in crate::ops::logsumexp) extent: usize,
    pub(in crate::ops::logsumexp) isa: Option<Isa>,
    pub(in crate::ops::logsumexp) row: usize,
    pub(in crate::ops::logsumexp) scale: S::Acc,
    pub(in crate::ops::logsumexp) published: S::Acc,
}

pub(in crate::ops::logsumexp) fn scatter<S: Storage>(row: Row<'_, S>) {
    if row.source.is_packed() {
        apply(
            row.isa,
            Span {
                source: row.source.packed_row(row.row),
                destination: row
                    .destination
                    .element_ptr(row.row.wrapping_mul(row.extent)),
                count: row.extent,
                scale: row.scale,
                published: row.published,
            },
        );
        return;
    }
    for step in 0..row.extent {
        let value = row.source.read(row.row, step);
        let index = logical_index(row.shape, row.reduced, row.kept, row.row, step);
        row.destination
            .store(index, element::<S>(value, (row.scale, row.published)));
    }
}

fn element<S: Storage>(value: S::Acc, scale: (S::Acc, S::Acc)) -> S::Acc {
    let (scale, published) = scale;
    scale * exponential(value - published)
}

struct Span<S: Storage> {
    source: *const S,
    destination: *mut S,
    count: usize,
    scale: S::Acc,
    published: S::Acc,
}

fn apply<S: Storage>(isa: Option<Isa>, span: Span<S>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = isa {
        // SAFETY: a packed suffix row is contiguous, initialized, and exclusive at the destination.
        // `isa` is one the runtime features allow.
        unsafe { vector::<S>(isa, span) };
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = isa;
    for index in 0..span.count {
        // SAFETY: the packed row covers `count` initialized inputs and exclusive outputs.
        unsafe { store_scalar(&span, index) };
    }
}

/// # Safety
/// `index` is inside the packed row's initialized source and exclusive destination.
unsafe fn store_scalar<S: Storage>(span: &Span<S>, index: usize) {
    // SAFETY: the caller proved this element.
    let value = unsafe { span.source.add(index).read_unaligned() }.widen();
    // SAFETY: the destination element is exclusive.
    unsafe {
        span.destination
            .add(index)
            .write_unaligned(S::narrow(element::<S>(value, (span.scale, span.published))));
    }
}

/// # Safety
/// The span is a packed row and `isa` is enabled on this host.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn vector<S: Storage>(isa: Isa, span: Span<S>) {
    // SAFETY: each arm's target features are the ones `isa` names.
    unsafe {
        match isa {
            Isa::Sse => sse_row::<S>(span),
            Isa::Avx2 => avx2_row::<S>(span),
            Isa::Avx512 => avx512_row::<S>(span),
        }
    }
}

macro_rules! isa_row {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// `span` is one packed suffix row, and the host has these features.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        #[inline(never)]
        unsafe fn $name<S: Storage>(span: Span<S>) {
            // SAFETY: the caller proved the packed row and these target features.
            unsafe { write_lanes::<S, <S::Acc as LaneElement>::$lanes>(span) }
        }
    };
}

isa_row!(sse_row, "sse2", Sse);
isa_row!(avx2_row, "avx2,fma", Avx2);
isa_row!(avx512_row, "avx512f", Avx512);

/// # Safety
/// The span is a packed row and the host supports `L`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn write_lanes<S, L>(span: Span<S>)
where
    S: Storage,
    L: LaneOps<Elem = S::Acc>,
{
    let scale = L::splat(span.scale);
    let published = L::splat(span.published);
    let mut index = 0;

    while index + L::WIDTH <= span.count {
        // SAFETY: the register lies inside the initialized source and exclusive destination.
        unsafe {
            let values = S::load::<L>(span.source.add(index));
            S::store_vec(
                span.destination.add(index),
                scale.mul(L::run_unary(Exp, values.sub(published))),
            );
        }
        index += L::WIDTH;
    }

    for position in index..span.count {
        // SAFETY: the tail element is inside the same row.
        unsafe { store_scalar(&span, position) };
    }
}

#[cfg(test)]
mod tests;
