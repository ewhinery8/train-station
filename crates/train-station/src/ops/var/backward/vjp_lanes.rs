//! Packed broadcast of one moment coefficient across a reduced row.
//!
//! The formula stays `(coefficient * (value - mean))`, or `seed * limit`
//! when a whole-tensor reduction has a nonpositive degree of freedom: the same two IEEE
//! operations at every width, never an FMA, with canonical NaNs. Strided rows stay scalar.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::canonical::CanonicalFloat;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::lane_ops::{LaneOps, canonical_nan};
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::row_walk::logical_index;
use crate::ops::shared::simd::Isa;
use crate::ops::var::kernels::typed_leaf::MomentRow;
use crate::ops::var::storage::{MomentFloat, MomentStorage};

use crate::ops::var::storage::MomentOutput;

/// Row constants for the variance gradient. `coefficient` already includes the seed.
#[derive(Clone, Copy)]
pub(in crate::ops::var) struct MomentCenter<F> {
    mean: F,
    coefficient: F,
    limit: bool,
}

#[allow(clippy::too_many_arguments)] // Extent, correction, domain, mean, and seed.
pub(in crate::ops::var) fn center<F: MomentFloat>(
    extent: usize,
    correction: usize,
    whole_tensor: bool,
    mean: F,
    seed: F,
) -> MomentCenter<F> {
    let degrees = extent as f64 - correction as f64;
    let limit = whole_tensor && degrees <= 0.0;
    let coefficient = if limit {
        seed
    } else {
        F::from_f64(2.0 / degrees) * seed
    };

    MomentCenter {
        mean,
        coefficient,
        limit,
    }
}

#[allow(clippy::too_many_arguments)] // Row, lease, coefficient, and the runtime ISA.
pub(in crate::ops::var) fn write_row<E: MomentStorage>(
    row: &MomentRow<'_, E>,
    destination: MomentOutput,
    center: MomentCenter<E::Float>,
    isa: Option<Isa>,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let extent = row.source().plan.reduced_extent();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if row.is_packed()
        && let Some(isa) = isa
        && extent >= lane_width::<E>(isa)
    {
        let job = PackedJob {
            row,
            destination: destination.0,
            base: row_base(row),
            extent,
            center,
        };

        // SAFETY: `isa` is a runtime feature subset of the host, and the row is a
        // packed exclusive span of `extent` initialized inputs and gradient slots.
        unsafe { write_isa(&job, isa) };
        return;
    }

    let _ = isa;
    write_scalar(row, destination, center);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn row_base<E: MomentStorage>(row: &MomentRow<'_, E>) -> usize {
    let source = row.source();
    logical_index(
        source.layout.shape(),
        source.plan.reduced(),
        source.plan.kept(),
        row.row(),
        0,
    )
}

fn write_scalar<E: MomentStorage>(
    row: &MomentRow<'_, E>,
    destination: MomentOutput,
    center: MomentCenter<E::Float>,
) {
    let source = row.source();
    let plan = source.plan;
    let shape = source.layout.shape();

    for step in 0..plan.reduced_extent() {
        let index = logical_index(shape, plan.reduced(), plan.kept(), row.row(), step);
        destination.store::<E>(index, apply_scalar(row.read(step), center));
    }
}

/// [`apply_lanes`] in the scalar register, so every width shares its NaN bits.
#[inline(always)]
fn apply_scalar<F: MomentFloat>(value: F, center: MomentCenter<F>) -> F {
    let mut output = F::ZERO;
    // SAFETY: the scalar register needs no ISA extension and `output` is one exclusive slot.
    unsafe { apply_lanes(F::Scalar::splat(value), center).store(&mut output) };
    output
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn lane_width<E: MomentStorage>(isa: Isa) -> usize {
    match isa {
        Isa::Sse => <E::Float as LaneElement>::Sse::WIDTH,
        Isa::Avx2 => <E::Float as LaneElement>::Avx2::WIDTH,
        Isa::Avx512 => <E::Float as LaneElement>::Avx512::WIDTH,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct PackedJob<'a, 'b, E: MomentStorage> {
    row: &'a MomentRow<'b, E>,
    destination: *mut u8,
    base: usize,
    extent: usize,
    center: MomentCenter<E::Float>,
}

/// # Safety
/// `isa` is supported by the host and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn write_isa<E: MomentStorage>(job: &PackedJob<'_, '_, E>, isa: Isa) {
    match isa {
        // SAFETY: the caller proved SSE2 and a live packed row.
        Isa::Sse => unsafe { write_sse(job) },
        // SAFETY: the caller proved AVX2 and a live packed row.
        Isa::Avx2 => unsafe { write_avx2(job) },
        // SAFETY: the caller proved AVX-512F and a live packed row.
        Isa::Avx512 => unsafe { write_avx512(job) },
    }
}

/// # Safety
/// The host supports SSE2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn write_sse<E: MomentStorage>(job: &PackedJob<'_, '_, E>) {
    write_lanes::<E, <E::Float as LaneElement>::Sse>(job);
}

/// # Safety
/// The host supports AVX2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn write_avx2<E: MomentStorage>(job: &PackedJob<'_, '_, E>) {
    write_lanes::<E, <E::Float as LaneElement>::Avx2>(job);
}

/// # Safety
/// The host supports AVX-512F and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn write_avx512<E: MomentStorage>(job: &PackedJob<'_, '_, E>) {
    write_lanes::<E, <E::Float as LaneElement>::Avx512>(job);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn write_lanes<E: MomentStorage, L: LaneOps<Elem = E::Float>>(job: &PackedJob<'_, '_, E>) {
    debug_assert_eq!(
        job.base + job.extent - 1,
        logical_index(
            job.row.source().layout.shape(),
            job.row.source().plan.reduced(),
            job.row.source().plan.kept(),
            job.row.row(),
            job.extent - 1,
        )
    );

    let mut step = 0;
    while step + L::WIDTH <= job.extent {
        let gradient = apply_lanes(job.row.load::<L>(step), job.center);
        store_lanes::<E, L>(job.destination, job.base + step, gradient);
        step += L::WIDTH;
    }

    let destination = MomentOutput(job.destination);
    while step < job.extent {
        destination.store::<E>(
            job.base + step,
            apply_scalar(job.row.read(step), job.center),
        );
        step += 1;
    }
}

/// `coefficient * (value - mean)`, or `coefficient * limit`. A NaN lane takes each primitive's
/// canonical NaN, the first NaN operand in written order ([`canonical_nan`]): with two NaN
/// operands the bare multiply leaves the payload to the compiler, which may swap its operands
/// at one width and not another. A finite register pays one compare and one branch; a non-NaN
/// lane has no NaN intermediate, so only a NaN lane repairs.
#[inline(always)]
fn apply_lanes<L: LaneOps>(values: L, center: MomentCenter<L::Elem>) -> L
where
    L::Elem: MomentFloat,
{
    let coefficient = L::splat(center.coefficient);
    if center.limit {
        let limit = L::select(
            values.cmpeq(L::splat(center.mean)),
            L::splat(L::Elem::from_f64(f64::NAN)),
            L::splat(L::Elem::from_f64(f64::INFINITY)),
        );
        return canonical_nan((coefficient, limit), coefficient.mul(limit));
    }

    let mean = L::splat(center.mean);
    let difference = values.sub(mean);
    let gradient = coefficient.mul(difference);
    if !gradient.cmpne(gradient).any() {
        return gradient;
    }

    let difference = canonical_nan((values, mean), difference);
    canonical_nan((coefficient, difference), coefficient.mul(difference))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn store_lanes<E: MomentStorage, L: LaneOps<Elem = E::Float>>(
    destination: *mut u8,
    index: usize,
    value: L,
) {
    if size_of::<E>() == size_of::<E::Float>() {
        // SAFETY: native packed slots are exclusive and in range for this vector.
        unsafe { value.store(destination.cast::<E::Float>().add(index)) };
        return;
    }

    let mut lanes = [E::Float::ZERO; 16];
    // SAFETY: the local buffer covers every supported register width.
    unsafe { value.store(lanes.as_mut_ptr()) };

    for (lane, stored) in lanes.iter().enumerate().take(L::WIDTH) {
        // SAFETY: each compressed slot is an exclusive element of this packed row.
        unsafe {
            destination
                .cast::<E>()
                .add(index + lane)
                .write_unaligned(E::compress(*stored));
        }
    }
}
