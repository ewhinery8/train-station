//! Packed norm gradients that are a broadcast scale of each lane.
//!
//! Orders that call `powf` stay on the scalar body: that call dominates, and the
//! following multiply is one dependent rounding. `p = 0`, `1`, `2`, and infinity
//! are only compares, absolute value, division, and multiplication, in the same
//! order as `fill_loaded`.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::norm::element::NormFloat;
use crate::ops::norm::element::NormStorage;
use crate::ops::norm::row::{NormOutput, NormRow};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::canonical::CanonicalFloat;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps, canonical_mul, scalar_nan_lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::LaneMask;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::row_walk::logical_index;
use crate::ops::shared::simd::Isa;

// The fields feed only the x86 vector fills; gating them would split every construction site.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(in crate::ops::norm) struct Algebraic<F> {
    pub order: f32,
    pub norm: F,
    pub grad: F,
}

/// Writes a packed row. Returns false when the row is strided, the runtime has
/// no vector ISA, the row is shorter than one register, or the order needs `powf`.
#[allow(clippy::too_many_arguments)] // Row, lease, base, norm facts, and the runtime ISA.
pub(in crate::ops::norm) fn try_fill<S: NormStorage>(
    row: &NormRow<'_, S>,
    destination: NormOutput,
    base: usize,
    algebraic: Algebraic<S::Accumulator>,
    isa: Option<Isa>,
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if row.is_packed()
        && scale_order(algebraic.order)
        && let Some(isa) = isa
        && row.extent() >= lane_width::<S>(isa)
    {
        let job = PackedJob {
            row,
            destination: destination.pointer(),
            base,
            extent: row.extent(),
            algebraic,
        };
        // SAFETY: `isa` is a runtime feature subset of the host, and the packed
        // row covers `extent` initialized inputs and exclusive gradient slots.
        unsafe { fill_isa(&job, isa) };
        return true;
    }

    let _ = (row, destination, base, algebraic, isa);
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn scale_order(order: f32) -> bool {
    order == 0.0 || order == 1.0 || order == 2.0 || order.is_infinite()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn lane_width<S: NormStorage>(isa: Isa) -> usize {
    match isa {
        Isa::Sse => <S::Accumulator as LaneElement>::Sse::WIDTH,
        Isa::Avx2 => <S::Accumulator as LaneElement>::Avx2::WIDTH,
        Isa::Avx512 => <S::Accumulator as LaneElement>::Avx512::WIDTH,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct PackedJob<'a, 'b, S: NormStorage> {
    row: &'a NormRow<'b, S>,
    destination: *mut u8,
    base: usize,
    extent: usize,
    algebraic: Algebraic<S::Accumulator>,
}

/// # Safety
/// `isa` is supported by the host and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn fill_isa<S: NormStorage>(job: &PackedJob<'_, '_, S>, isa: Isa) {
    match isa {
        // SAFETY: the caller proved SSE2 and a live packed row.
        Isa::Sse => unsafe { fill_sse(job) },
        // SAFETY: the caller proved AVX2 and a live packed row.
        Isa::Avx2 => unsafe { fill_avx2(job) },
        // SAFETY: the caller proved AVX-512F and a live packed row.
        Isa::Avx512 => unsafe { fill_avx512(job) },
    }
}

/// # Safety
/// The host supports SSE2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn fill_sse<S: NormStorage>(job: &PackedJob<'_, '_, S>) {
    fill_lanes::<S, <S::Accumulator as LaneElement>::Sse>(job);
}

/// # Safety
/// The host supports AVX2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn fill_avx2<S: NormStorage>(job: &PackedJob<'_, '_, S>) {
    fill_lanes::<S, <S::Accumulator as LaneElement>::Avx2>(job);
}

/// # Safety
/// The host supports AVX-512F and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn fill_avx512<S: NormStorage>(job: &PackedJob<'_, '_, S>) {
    fill_lanes::<S, <S::Accumulator as LaneElement>::Avx512>(job);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn fill_lanes<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(job: &PackedJob<'_, '_, S>) {
    let source = job.row.source();
    debug_assert_eq!(
        job.base + job.extent - 1,
        logical_index(
            source.layout.shape(),
            source.plan.reduced(),
            source.plan.kept(),
            job.row.row(),
            job.extent - 1,
        )
    );

    let algebraic = &job.algebraic;
    if algebraic.order == 0.0 {
        store_constant::<S, L>(job, S::Accumulator::ZERO);
        return;
    }

    if algebraic.order == 1.0 {
        let grad = algebraic.grad;
        walk::<S, L>(
            job,
            |value| sign_lanes(value).mul(L::splat(grad)),
            |value| value.sign_zero() * grad,
        );
        return;
    }
    if algebraic.order == 2.0 {
        fill_euclidean::<S, L>(job);
        return;
    }

    fill_infinity::<S, L>(job);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn fill_euclidean<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(job: &PackedJob<'_, '_, S>) {
    let algebraic = &job.algebraic;
    if algebraic.norm == S::Accumulator::ZERO {
        // One `grad * 0` covers every lane, including a nonfinite seed.
        store_constant::<S, L>(job, algebraic.grad * S::Accumulator::ZERO);
        return;
    }

    let norm = algebraic.norm;
    let grad = algebraic.grad;
    walk::<S, L>(
        job,
        |value| L::splat(grad).mul(value.div(L::splat(norm))),
        // NaN lanes and the tail take the multiply's canonical NaN: with a NaN seed and a NaN
        // norm, the bare product's payload follows the operand order the compiler picks.
        |value| canonical_mul(grad, value / norm),
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn fill_infinity<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(job: &PackedJob<'_, '_, S>) {
    let algebraic = &job.algebraic;
    let norm = algebraic.norm;
    let share = algebraic.grad / S::Accumulator::count(count_tied::<S, L>(job));
    let one = S::Accumulator::ONE;
    let zero = S::Accumulator::ZERO;

    walk::<S, L>(
        job,
        |value| {
            let tied = value.abs().cmpeq(L::splat(norm)).or(value.cmpne(value));
            sign_lanes(value).mul(L::splat(share).mul(L::select(
                tied,
                L::splat(one),
                L::splat(zero),
            )))
        },
        |value| {
            let mask = if value.abs() == norm || value.is_nan() {
                one
            } else {
                zero
            };
            value.sign_zero() * (share * mask)
        },
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sign_lanes<L: LaneOps>(value: L) -> L
where
    L::Elem: NormFloat,
{
    let zero = L::splat(L::Elem::ZERO);
    let nonzero = value.cmpne(zero).and(value.cmpeq(value));
    let negative = L::splat(L::Elem::ZERO - L::Elem::ONE);
    let direction = L::select(value.cmpeq(value.abs()), L::splat(L::Elem::ONE), negative);
    L::select(nonzero, direction, zero)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn count_tied<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(
    job: &PackedJob<'_, '_, S>,
) -> usize {
    let norm = job.algebraic.norm;
    let mut step = 0;
    let mut tied = 0usize;

    while step + L::WIDTH <= job.extent {
        tied += mask_count(job.row.load::<L>(step), norm);
        step += L::WIDTH;
    }

    while step < job.extent {
        let value = job.row.read(step);
        if value.abs() == norm || value.is_nan() {
            tied += 1;
        }
        step += 1;
    }

    tied
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn mask_count<L: LaneOps>(values: L, norm: L::Elem) -> usize
where
    L::Elem: NormFloat,
{
    let tied = values.abs().cmpeq(L::splat(norm)).or(values.cmpne(values));
    let flags = L::select(tied, L::splat(L::Elem::ONE), L::splat(L::Elem::ZERO));
    let mut lanes = [L::Elem::ZERO; 16];
    // SAFETY: the local buffer covers every supported register width.
    unsafe { flags.store(lanes.as_mut_ptr()) };
    lanes
        .iter()
        .take(L::WIDTH)
        .filter(|value| **value != L::Elem::ZERO)
        .count()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn walk<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(
    job: &PackedJob<'_, '_, S>,
    map: impl Fn(L) -> L,
    tail: impl Fn(S::Accumulator) -> S::Accumulator,
) {
    let mut step = 0;
    while step + L::WIDTH <= job.extent {
        let loaded = job.row.load::<L>(step);
        let gradient = scalar_nan_lanes(loaded, map(loaded), &tail);
        store_lanes::<S, L>(job.destination, job.base + step, gradient);
        step += L::WIDTH;
    }

    let destination = NormOutput::new(job.destination);
    while step < job.extent {
        destination.store::<S>((0, job.base + step), tail(job.row.read(step)));
        step += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn store_constant<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(
    job: &PackedJob<'_, '_, S>,
    value: S::Accumulator,
) {
    let lanes = L::splat(value);
    let mut step = 0;

    while step + L::WIDTH <= job.extent {
        store_lanes::<S, L>(job.destination, job.base + step, lanes);
        step += L::WIDTH;
    }

    let destination = NormOutput::new(job.destination);
    while step < job.extent {
        destination.store::<S>((0, job.base + step), value);
        step += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn store_lanes<S: NormStorage, L: LaneOps<Elem = S::Accumulator>>(
    destination: *mut u8,
    index: usize,
    value: L,
) {
    if size_of::<S>() == size_of::<S::Accumulator>() {
        // SAFETY: native packed slots are exclusive and in range for this vector.
        unsafe { value.store(destination.cast::<S::Accumulator>().add(index)) };
        return;
    }

    let mut lanes = [S::Accumulator::ZERO; 16];
    // SAFETY: the local buffer covers every supported register width.
    unsafe { value.store(lanes.as_mut_ptr()) };

    for (lane, stored) in lanes.iter().enumerate().take(L::WIDTH) {
        // SAFETY: each narrowed slot is an exclusive element of this packed row.
        unsafe {
            destination
                .cast::<S>()
                .add(index + lane)
                .write_unaligned(S::narrow(*stored));
        }
    }
}
