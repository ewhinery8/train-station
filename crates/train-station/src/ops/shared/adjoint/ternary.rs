//! Same-shape ternary adjoint. One pass reads the seed and both operands.

#![allow(clippy::too_many_arguments)]

use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::{KernelConfiguration, partition_contiguous};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::pointwise::{pointwise_schedule, preferred_isa};
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, elementwise_force, publish_checked, take_adjoint_panic,
};
use crate::ops::shared::bodies::TernaryBody;
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::SpanClass;
use crate::runtime::TeamGrant;
use crate::tensor::Tensor;

/// Right-div gradient `(-seed) * ((left / right) / right)`, IEEE division order.
#[derive(Clone, Copy)]
pub(crate) struct DivRightGrad;

impl TernaryBody for DivRightGrad {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L {
        right_slope(seed, left, right)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, seed: L, left: L, right: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;

        let ratio = round_lanes::<H, L>(left.div(right));
        let slope = round_lanes::<H, L>(ratio.div(right));
        seed.neg().mul(slope)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, seed: L, left: L, right: L) -> L {
        right_slope(seed, left, right)
    }
}

#[inline(always)]
fn right_slope<L: LaneOps>(seed: L, left: L, right: L) -> L {
    seed.neg().mul(left.div(right).div(right))
}

/// [`ternary_vjp_of`] for F32 tensors.
pub(crate) fn ternary_vjp<B: TernaryBody>(
    body: B,
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    ternary_vjp_of::<B, f32>(body, seed, left, right)
}

/// [`ternary_vjp_of`] in the element type of `seed`. Only a body with an F64 form builds here.
pub(crate) fn ternary_vjp_dtyped<B: TernaryBody>(
    body: B,
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    if seed.dtype().identity() == crate::dtype::F64_DTYPE.identity() {
        ternary_vjp_of::<B, f64>(body, seed, left, right)
    } else if seed.dtype().identity() == crate::dtype::F16_DTYPE.identity() {
        ternary_vjp_of::<B, crate::dtype::F16>(body, seed, left, right)
    } else if seed.dtype().identity() == crate::dtype::BF16_DTYPE.identity() {
        ternary_vjp_of::<B, crate::dtype::Bf16>(body, seed, left, right)
    } else {
        ternary_vjp_of::<B, f32>(body, seed, left, right)
    }
}

/// Evaluate `(seed, left, right)` into one checked block of `E`. Three reads, one write.
///
/// # Errors
///
/// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) unless the seed is `E`.
pub(crate) fn ternary_vjp_of<B: TernaryBody, E: LaneElement>(
    body: B,
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    let runtime = seed.value().runtime();
    let seed_lease = Value::realize(seed.value())?;
    let left_lease = Value::realize(left.value())?;
    let right_lease = Value::realize(right.value())?;
    let mut checked = checkout_for::<E>(runtime, seed.shape(), seed.value().dtype())?;
    let numel = checked.layout.numel();

    let packed = [seed.layout(), left.layout(), right.layout()]
        .into_iter()
        .all(|layout| layout.is_contiguous() && layout.numel() == numel);
    let class = if packed {
        SpanClass::PackedContiguous
    } else {
        SpanClass::GeneralStrided
    };
    let isa = class.is_vector().then(|| preferred_isa(runtime)).flatten();
    let schedule = pointwise_schedule(
        runtime,
        &[
            seed.layout(),
            left.layout(),
            right.layout(),
            &checked.layout,
        ],
        class,
        isa,
    )?;

    let work = TernaryWork {
        body,
        seed: seed_lease.as_ptr(),
        left: left_lease.as_ptr(),
        right: right_lease.as_ptr(),
        destination: checked.allocation.as_mut_ptr(),
        seed_layout: seed.layout(),
        left_layout: left.layout(),
        right_layout: right.layout(),
        destination_layout: &checked.layout,
        isa,
        packed,
        panic_after_admit: take_adjoint_panic(),
    };

    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred(),
            candidates: schedule.stored(),
            forced: elementwise_force(runtime),
            kernel_name: "adjoint_ternary_cpu",
            kernel_version: "1.0.0",
        },
        |grant, bound| run_ternary::<B, E>(grant, bound, &work),
    )?;

    drop(right_lease);
    drop(left_lease);
    drop(seed_lease);

    Ok(publish_checked(runtime, checked))
}

fn run_ternary<B: TernaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &TernaryWork<'_, B>,
) -> Result<(), TensorError> {
    if work.packed {
        run_packed::<B, E>(grant, configuration, work)
    } else {
        run_strided::<B, E>(grant, work)
    }
}

fn run_packed<B: TernaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &TernaryWork<'_, B>,
) -> Result<(), TensorError> {
    let workers = configuration.workers().max(1) as usize;
    let numel = work.destination_layout.numel();

    grant.run(move |rank| {
        note_worker(work, rank);
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);
        if start >= end {
            return;
        }

        let seed = element_ptr::<E>(work.seed, work.seed_layout);
        let left = element_ptr::<E>(work.left, work.left_layout);
        let right = element_ptr::<E>(work.right, work.right_layout);
        let destination = element_ptr::<E>(work.destination, work.destination_layout).cast_mut();

        // SAFETY: this rank owns [start, end) of four disjoint packed f32 spans.
        unsafe {
            dispatch_packed::<B, E>(
                work.body,
                work.isa,
                seed,
                left,
                right,
                destination,
                start,
                end,
            )
        };
    })
}

fn run_strided<B: TernaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    work: &TernaryWork<'_, B>,
) -> Result<(), TensorError> {
    grant.run(move |rank| {
        note_worker(work, rank);
        if rank == 0 {
            write_strided::<B, E>(work);
        }
    })
}

#[inline(always)]
fn element_ptr<E>(base: *const u8, layout: &Layout) -> *const E {
    base.wrapping_add(layout.byte_offset()).cast()
}

/// # Safety
/// The host supports `isa` when it is `Some`; `seed`, `left` and `right` address initialized
/// elements and `out` addresses exclusive element slots for the indices `start..end`, a disjoint
/// packed partition.
unsafe fn dispatch_packed<B: TernaryBody, E: LaneElement>(
    body: B,
    isa: Option<Isa>,
    seed: *const E,
    left: *const E,
    right: *const E,
    out: *mut E,
    start: usize,
    end: usize,
) {
    match isa {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Sse) => {
            // SAFETY: the caller enabled this ISA and proved the packed partition.
            unsafe { ternary_sse::<B, E>(body, seed, left, right, out, start, end) }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx2) => {
            // SAFETY: the caller enabled this ISA and proved the packed partition.
            unsafe { ternary_avx2::<B, E>(body, seed, left, right, out, start, end) }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx512) => {
            // SAFETY: the caller enabled this ISA and proved the packed partition.
            unsafe { ternary_avx512::<B, E>(body, seed, left, right, out, start, end) }
        }
        _ => {
            // SAFETY: the caller enabled this ISA and proved the packed partition.
            unsafe { ternary_packed::<B, E::Scalar>(body, seed, left, right, out, start, end) }
        }
    }
}

/// # Safety
/// `seed`, `left` and `right` address initialized elements and `out` addresses exclusive element
/// slots for the indices `start..end`, a disjoint packed partition; the host supports the ISA of
/// `L`.
#[inline(always)]
unsafe fn ternary_packed<B: TernaryBody, L: LaneOps>(
    body: B,
    seed: *const L::Elem,
    left: *const L::Elem,
    right: *const L::Elem,
    out: *mut L::Elem,
    start: usize,
    end: usize,
) {
    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;
    while index < wide_end {
        // SAFETY: index + WIDTH stays inside the packed partition.
        unsafe {
            let value = L::run_ternary(
                body,
                L::load(seed.add(index)),
                L::load(left.add(index)),
                L::load(right.add(index)),
            );
            L::store(value, out.add(index));
        }
        index += L::WIDTH;
    }
    while index < end {
        // SAFETY: one initialized element and one exclusive output slot.
        unsafe {
            let value = <L::Elem as LaneElement>::Scalar::run_ternary(
                body,
                <L::Elem as LaneElement>::Scalar::load(seed.add(index)),
                <L::Elem as LaneElement>::Scalar::load(left.add(index)),
                <L::Elem as LaneElement>::Scalar::load(right.add(index)),
            );
            value.store(out.add(index));
        }
        index += 1;
    }
}

/// # Safety
/// The host supports SSE2.
/// As `ternary_packed`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn ternary_sse<B: TernaryBody, E: LaneElement>(
    body: B,
    seed: *const E,
    left: *const E,
    right: *const E,
    out: *mut E,
    start: usize,
    end: usize,
) {
    // SAFETY: caller enabled SSE2 and proved the packed partition.
    unsafe {
        ternary_packed::<B, <E as LaneElement>::Sse>(body, seed, left, right, out, start, end)
    };
}

/// # Safety
/// The host supports AVX2 and FMA.
/// As `ternary_packed`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn ternary_avx2<B: TernaryBody, E: LaneElement>(
    body: B,
    seed: *const E,
    left: *const E,
    right: *const E,
    out: *mut E,
    start: usize,
    end: usize,
) {
    // SAFETY: caller enabled AVX2+FMA and proved the packed partition.
    unsafe {
        ternary_packed::<B, <E as LaneElement>::Avx2>(body, seed, left, right, out, start, end)
    };
}

/// # Safety
/// The host supports AVX-512F.
/// As `ternary_packed`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn ternary_avx512<B: TernaryBody, E: LaneElement>(
    body: B,
    seed: *const E,
    left: *const E,
    right: *const E,
    out: *mut E,
    start: usize,
    end: usize,
) {
    // SAFETY: caller enabled AVX-512F and proved the packed partition. Not run without avx512f.
    unsafe {
        ternary_packed::<B, <E as LaneElement>::Avx512>(body, seed, left, right, out, start, end)
    };
}

fn write_strided<B: TernaryBody, E: LaneElement>(work: &TernaryWork<'_, B>) {
    let rank = work.destination_layout.rank();
    let mut coords = [0usize; INLINE_RANK];
    let mut rows = [[0isize; INLINE_RANK]; 4];

    if rank <= INLINE_RANK {
        copy_strides(work, &mut rows, rank);
        walk::<B, E>(
            work,
            &mut coords[..rank],
            [
                &rows[0][..rank],
                &rows[1][..rank],
                &rows[2][..rank],
                &rows[3][..rank],
            ],
        );
        return;
    }

    let mut coords_heap = vec![0usize; rank];
    let mut stride_heap = vec![0isize; rank * 4];

    for (lane, layout) in [
        work.seed_layout,
        work.left_layout,
        work.right_layout,
        work.destination_layout,
    ]
    .into_iter()
    .enumerate()
    {
        stride_heap[lane * rank..(lane + 1) * rank].copy_from_slice(layout.byte_strides());
    }

    walk::<B, E>(
        work,
        &mut coords_heap,
        [
            &stride_heap[..rank],
            &stride_heap[rank..rank * 2],
            &stride_heap[rank * 2..rank * 3],
            &stride_heap[rank * 3..],
        ],
    );
}

fn copy_strides<B: TernaryBody>(
    work: &TernaryWork<'_, B>,
    rows: &mut [[isize; INLINE_RANK]; 4],
    rank: usize,
) {
    for (row, layout) in rows.iter_mut().zip([
        work.seed_layout,
        work.left_layout,
        work.right_layout,
        work.destination_layout,
    ]) {
        row[..rank].copy_from_slice(&layout.byte_strides()[..rank]);
    }
}

fn walk<B: TernaryBody, E: LaneElement>(
    work: &TernaryWork<'_, B>,
    coords: &mut [usize],
    strides: [&[isize]; 4],
) {
    let shape = work.destination_layout.shape();
    let numel = work.destination_layout.numel();
    if numel == 0 {
        return;
    }

    let bases = [work.seed, work.left, work.right, work.destination];
    let mut offsets = [
        work.seed_layout.byte_offset(),
        work.left_layout.byte_offset(),
        work.right_layout.byte_offset(),
        work.destination_layout.byte_offset(),
    ];

    for index in 0..numel {
        // SAFETY: odometer offsets stay on layout-proven scalar addresses.
        unsafe {
            let seed = E::Scalar::load(bases[0].add(offsets[0]).cast());
            let left = E::Scalar::load(bases[1].add(offsets[1]).cast());
            let right = E::Scalar::load(bases[2].add(offsets[2]).cast());
            let out = bases[3].add(offsets[3]).cast::<E>().cast_mut();
            E::Scalar::run_ternary(work.body, seed, left, right).store(out);
        }

        if index + 1 == numel {
            break;
        }
        advance(shape, coords, strides, &mut offsets);
    }
}

fn advance(
    shape: &[usize],
    coords: &mut [usize],
    strides: [&[isize]; 4],
    offsets: &mut [usize; 4],
) {
    for dim in (0..shape.len()).rev() {
        if coords[dim] + 1 < shape[dim] {
            coords[dim] += 1;

            for lane in 0..4 {
                offsets[lane] = offsets[lane].wrapping_add_signed(strides[lane][dim]);
            }
            return;
        }

        for lane in 0..4 {
            offsets[lane] =
                offsets[lane].wrapping_sub((strides[lane][dim] as usize).wrapping_mul(coords[dim]));
        }

        coords[dim] = 0;
    }
}

fn note_worker<B: TernaryBody>(work: &TernaryWork<'_, B>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    if work.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}

struct TernaryWork<'a, B> {
    body: B,
    seed: *const u8,
    left: *const u8,
    right: *const u8,
    destination: *mut u8,
    seed_layout: &'a Layout,
    left_layout: &'a Layout,
    right_layout: &'a Layout,
    destination_layout: &'a Layout,
    isa: Option<Isa>,
    packed: bool,
    panic_after_admit: bool,
}

// SAFETY: the owner holds the three input leases and the output checkout through the join.
unsafe impl<B: TernaryBody> Send for TernaryWork<'_, B> {}
// SAFETY: packed workers write disjoint ranges. The strided walk runs on rank 0 only.
unsafe impl<B: TernaryBody> Sync for TernaryWork<'_, B> {}
