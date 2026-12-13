//! Packed `seed * (product / value)` for a row that contains no zero.
//!
//! Zero-count rows stay on the scalar prefix scan. Division is `product / value`
//! and the seed multiply follows it, with no FMA.

use crate::dtype::F32Storage;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::{LaneElement, LaneOps, canonical_mul, scalar_nan_lanes};
use crate::ops::shared::simd::Isa;

#[allow(clippy::too_many_arguments)] // Source, lease, extent, product, seed, and ISA.
pub(in crate::ops::product) fn scale_row<H: F32Storage>(
    source: *const H,
    destination: *mut H,
    extent: usize,
    product: f32,
    scale: f32,
    isa: Option<Isa>,
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = isa
        && extent >= lane_width(isa)
    {
        let job = Quotient {
            source,
            destination,
            extent,
            product,
            scale,
        };
        // SAFETY: `isa` is a runtime feature subset of the host. `source` is a
        // packed initialized row and `destination` is the exclusive gradient row.
        unsafe { scale_isa(&job, isa) };
        return true;
    }

    let _ = (source, destination, extent, product, scale, isa);
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn lane_width(isa: Isa) -> usize {
    match isa {
        Isa::Sse => <f32 as LaneElement>::Sse::WIDTH,
        Isa::Avx2 => <f32 as LaneElement>::Avx2::WIDTH,
        Isa::Avx512 => <f32 as LaneElement>::Avx512::WIDTH,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Quotient<H> {
    source: *const H,
    destination: *mut H,
    extent: usize,
    product: f32,
    scale: f32,
}

/// # Safety
/// `isa` is supported by the host and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn scale_isa<H: F32Storage>(job: &Quotient<H>, isa: Isa) {
    match isa {
        // SAFETY: the caller proved SSE2 and a live packed row.
        Isa::Sse => unsafe { scale_sse(job) },
        // SAFETY: the caller proved AVX2 and a live packed row.
        Isa::Avx2 => unsafe { scale_avx2(job) },
        // SAFETY: the caller proved AVX-512F and a live packed row.
        Isa::Avx512 => unsafe { scale_avx512(job) },
    }
}

/// # Safety
/// The host supports SSE2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn scale_sse<H: F32Storage>(job: &Quotient<H>) {
    scale_lanes::<H, <f32 as LaneElement>::Sse>(job);
}

/// # Safety
/// The host supports AVX2 and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scale_avx2<H: F32Storage>(job: &Quotient<H>) {
    scale_lanes::<H, <f32 as LaneElement>::Avx2>(job);
}

/// # Safety
/// The host supports AVX-512F and `job` addresses one live packed row.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn scale_avx512<H: F32Storage>(job: &Quotient<H>) {
    scale_lanes::<H, <f32 as LaneElement>::Avx512>(job);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn scale_lanes<H: F32Storage, L: LaneOps<Elem = f32>>(job: &Quotient<H>) {
    let product = L::splat(job.product);
    let scale = L::splat(job.scale);
    let mut step = 0;
    while step + L::WIDTH <= job.extent {
        let value = load_lanes::<H, L>(job.source, step);
        // `scale * (product / value)`, the scalar row's association.
        // NaN lanes take the multiply's canonical NaN: with a NaN scale and a NaN quotient,
        // the bare product's payload follows the operand order the compiler picks.
        let gradient = scalar_nan_lanes(value, scale.mul(product.div(value)), |value| {
            canonical_mul(job.scale, job.product / value)
        });
        store_lanes::<H, L>(job.destination, step, gradient);
        step += L::WIDTH;
    }

    while step < job.extent {
        let value = read_scalar::<H>(job.source, step);
        // SAFETY: the tail slot is an exclusive element of this packed gradient row.
        unsafe {
            job.destination
                .add(step)
                .write_unaligned(H::compress(canonical_mul(job.scale, job.product / value)));
        }
        step += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn load_lanes<H: F32Storage, L: LaneOps<Elem = f32>>(source: *const H, step: usize) -> L {
    if size_of::<H>() == size_of::<f32>() {
        // SAFETY: the caller proved a complete initialized vector of native f32 values.
        return unsafe { L::load(source.cast::<f32>().add(step)) };
    }

    let mut lanes = [0.0f32; 16];
    for (lane, value) in lanes.iter_mut().enumerate().take(L::WIDTH) {
        *value = read_scalar(source, step + lane);
    }

    // SAFETY: the local buffer holds one initialized register.
    unsafe { L::load(lanes.as_ptr()) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn read_scalar<H: F32Storage>(source: *const H, step: usize) -> f32 {
    // SAFETY: `step` is inside the packed initialized row.
    unsafe { source.add(step).read_unaligned() }.expand()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn store_lanes<H: F32Storage, L: LaneOps<Elem = f32>>(destination: *mut H, step: usize, value: L) {
    if size_of::<H>() == size_of::<f32>() {
        // SAFETY: native packed slots are exclusive and in range for this vector.
        unsafe { value.store(destination.cast::<f32>().add(step)) };
        return;
    }
    let mut lanes = [0.0f32; 16];
    // SAFETY: the local buffer covers every supported register width.
    unsafe { value.store(lanes.as_mut_ptr()) };

    for (lane, stored) in lanes.iter().enumerate().take(L::WIDTH) {
        // SAFETY: each compressed slot is an exclusive element of this packed row.
        unsafe {
            destination
                .add(step + lane)
                .write_unaligned(H::compress(*stored));
        }
    }
}
