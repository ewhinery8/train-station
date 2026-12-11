//! Direct checked-pool pointwise adjoints.
//!
//! [`pair`] writes one or both partials of a ternary adjoint in a single pass.

#![allow(clippy::too_many_arguments)]

mod pair;
pub(crate) use pair::{FusedPair, PairDemand, PairGradients, fused_pair_dtyped};

use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, KernelConfiguration, LiveSpan, elementwise_candidates, layout_access,
    partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, elementwise_force, prefer_schedule, publish_checked,
    take_adjoint_panic,
};
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::cpu::{Offsets, StridedAxes, advance_offsets, fill_input_strides};
use crate::ops::shared::drivers::live::{LiveJob, drive_binary};
use crate::ops::shared::drivers::packed_binary_tile;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::drivers::run::mask_tail;
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::{SpanClass, binary_plan, binary_span_class};
use crate::runtime::{Runtime, TeamGrant};
use crate::tensor::Tensor;

/// [`binary_vjp_of`] for F32 tensors.
pub(crate) fn binary_vjp<B: BinaryBody>(
    body: B,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    binary_vjp_of::<B, f32>(body, left, right)
}

/// [`binary_vjp_of`] in the element type of `left`. Only a body with an F64 form builds here.
pub(crate) fn binary_vjp_dtyped<B: BinaryBody>(
    body: B,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    if left.dtype().identity() == crate::dtype::F64_DTYPE.identity() {
        binary_vjp_of::<B, f64>(body, left, right)
    } else if left.dtype().identity() == crate::dtype::F16_DTYPE.identity() {
        binary_vjp_of::<B, crate::dtype::F16>(body, left, right)
    } else if left.dtype().identity() == crate::dtype::BF16_DTYPE.identity() {
        binary_vjp_of::<B, crate::dtype::Bf16>(body, left, right)
    } else {
        binary_vjp_of::<B, f32>(body, left, right)
    }
}

/// Evaluate a same-output-shape binary VJP body directly into a checked pool block of `E`.
///
/// # Errors
///
/// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) unless `left` is `E`.
pub(crate) fn binary_vjp_of<B: BinaryBody, E: LaneElement>(
    body: B,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    let runtime = left.value().runtime();
    let left_lease = Value::realize(left.value())?;
    let right_lease = Value::realize(right.value())?;
    let mut checked = checkout_for::<E>(runtime, left.shape(), left.value().dtype())?;
    let class = binary_span_class(left.layout(), right.layout(), &checked.layout);
    let isa = class.is_vector().then(|| preferred_isa(runtime)).flatten();
    let schedule = pointwise_schedule(
        runtime,
        &[left.layout(), right.layout(), &checked.layout],
        class,
        isa,
    )?;

    let work = BinaryWork {
        body,
        left: left_lease.as_ptr(),
        right: right_lease.as_ptr(),
        destination: checked.allocation.as_mut_ptr(),
        left_layout: left.layout(),
        right_layout: right.layout(),
        destination_layout: &checked.layout,
        isa,
        panic_after_admit: take_adjoint_panic(),
    };

    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred,
            candidates: schedule.stored(),
            forced: elementwise_force(runtime),
            kernel_name: "adjoint_pointwise_cpu",
            kernel_version: "1.0.0",
        },
        |grant, bound| run_pointwise::<B, E>(grant, bound, &work),
    )?;

    drop(right_lease);
    drop(left_lease);

    Ok(publish_checked(runtime, checked))
}

pub(crate) struct PointwiseSchedule {
    preferred: KernelConfiguration,
    candidates: [KernelConfiguration; 8],
    length: usize,
}

impl PointwiseSchedule {
    #[inline]
    pub(crate) fn preferred(&self) -> KernelConfiguration {
        self.preferred
    }

    #[inline]
    pub(crate) fn stored(&self) -> &[KernelConfiguration] {
        &self.candidates[..self.length]
    }
}

pub(crate) fn pointwise_schedule(
    runtime: &Runtime,
    layouts: &[&Layout],
    class: SpanClass,
    isa: Option<Isa>,
) -> Result<PointwiseSchedule, TensorError> {
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;
    let (logical_bytes, cache_bytes, issued_bytes) = pointwise_traffic(layouts);

    let span = match class {
        SpanClass::PackedContiguous => LiveSpan::Packed,
        SpanClass::ScalarSplat => LiveSpan::ScalarSplat,
        SpanClass::RowBroadcast => LiveSpan::RowBroadcast,
        SpanClass::ContiguousInner => LiveSpan::ContiguousInner,
        SpanClass::GeneralStrided => LiveSpan::General,
    };

    let lane = if class.is_vector() {
        isa.map_or(IsaLane::Scalar, Isa::lane)
    } else {
        IsaLane::Scalar
    };

    let set = elementwise_candidates(ElementwiseSpec {
        isa: lane,
        span,
        numel: layouts.last().map(|layout| layout.numel()).unwrap_or(0),
        worker_limit,
        flops_per_element: 2,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: layouts
            .last()
            .map_or(4, |layout| layout.element_stride() as u16),
        proposal: Proposal::SEED,
    });

    let slice = set.as_slice();
    let mut candidates = [KernelConfiguration::OPAQUE; 8];
    candidates[..slice.len()].copy_from_slice(slice);

    Ok(PointwiseSchedule {
        preferred: prefer_schedule(slice),
        candidates,
        length: slice.len(),
    })
}

fn pointwise_traffic(layouts: &[&Layout]) -> (u64, u64, u64) {
    let consumer = layouts.last().map(|layout| layout.numel()).unwrap_or(0) as u64;

    let mut logical = 0u64;
    let mut cache = 0u64;
    let mut issued = 0u64;

    for layout in layouts {
        let numel = layout.numel() as u64;
        let uses = if numel == 0 {
            0
        } else if numel < consumer {
            consumer
        } else {
            numel
        };

        let (logical_i, cache_i, issued_i) = layout_access(layout, uses);
        logical = logical.saturating_add(logical_i);
        cache = cache.saturating_add(cache_i);
        issued = issued.saturating_add(issued_i);
    }

    (logical, cache, issued)
}

pub(crate) fn preferred_isa(runtime: &Runtime) -> Option<Isa> {
    let features = runtime.cpu_features();
    [Isa::Avx2, Isa::Avx512, Isa::Sse]
        .into_iter()
        .find(|isa| features.contains_isa(*isa))
}

fn run_pointwise<B: BinaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &BinaryWork<'_, B>,
) -> Result<(), TensorError> {
    let class = binary_span_class(work.left_layout, work.right_layout, work.destination_layout);
    match class {
        SpanClass::PackedContiguous => run_packed::<B, E>(grant, configuration, work),
        SpanClass::GeneralStrided => run_strided::<B, E>(grant, work),
        SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner => {
            run_live::<B, E>(
                grant,
                configuration,
                work,
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                class,
            )
        }
    }
}

fn run_live<B: BinaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &BinaryWork<'_, B>,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] class: SpanClass,
) -> Result<(), TensorError> {
    let plan = binary_plan(work.left_layout, work.right_layout, work.destination_layout);
    let workers = configuration.workers().max(1) as usize;
    let numel = work.destination_layout.numel();

    grant.run(move |rank| {
        note_worker(work, rank);
        let (start, end) = partition_contiguous(numel, rank, workers);
        if start >= end {
            return;
        }

        let job = LiveJob {
            plan: &plan,
            inputs: [work.left, work.right],
            output: work.destination,
            start,
            end,
        };

        // SAFETY: the plan maps live initialized inputs to this rank's disjoint output span.
        // Leases and the exclusive checkout outlive the join; preferred_isa checks host features.
        unsafe {
            match work.isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(isa) => {
                    crate::ops::shared::drivers::x86::run_live_binary::<B, E>(
                        work.body, isa, class, job,
                    );
                }
                _ => {
                    drive_binary::<B, E::Scalar>(work.body, &job);
                }
            }
        }
    })
}

fn run_packed<B: BinaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &BinaryWork<'_, B>,
) -> Result<(), TensorError> {
    let workers = configuration.workers().max(1) as usize;
    let numel = work.destination_layout.numel();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let mask_tail = mask_tail(work.isa, configuration.tail());

    grant.run(move |rank| {
        note_worker(work, rank);
        let (start, end) = partition_contiguous(numel, rank, workers);
        if start >= end {
            return;
        }

        let left = work
            .left
            .wrapping_add(work.left_layout.byte_offset())
            .cast::<E>();
        let right = work
            .right
            .wrapping_add(work.right_layout.byte_offset())
            .cast::<E>();
        let destination = work
            .destination
            .wrapping_add(work.destination_layout.byte_offset())
            .cast::<E>();

        // SAFETY: packed layouts cover start..end in the live inputs and exclusive checkout.
        // Partitions do not overlap; preferred_isa checks every required feature, including FMA.
        unsafe {
            match work.isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(isa) => {
                    crate::ops::shared::drivers::x86::run_packed_binary::<B, E>(
                        work.body,
                        isa,
                        mask_tail,
                        left,
                        right,
                        destination,
                        start,
                        end,
                    );
                }
                _ => {
                    packed_binary_tile::<B, E::Scalar>(
                        work.body,
                        left,
                        right,
                        destination,
                        start,
                        end,
                        false,
                    );
                }
            }
        }
    })
}

fn run_strided<B: BinaryBody, E: LaneElement>(
    grant: &TeamGrant<'_>,
    work: &BinaryWork<'_, B>,
) -> Result<(), TensorError> {
    grant.run(move |rank| {
        note_worker(work, rank);
        if rank != 0 || work.destination_layout.numel() == 0 {
            return;
        }

        let rank = work.destination_layout.rank();
        let mut inline_left = [0isize; INLINE_RANK];
        let mut inline_right = [0isize; INLINE_RANK];
        let mut inline_coords = [0usize; INLINE_RANK];
        let (mut heap_left, mut heap_right, mut heap_coords);

        let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
            (
                &mut inline_left[..rank],
                &mut inline_right[..rank],
                &mut inline_coords[..rank],
            )
        } else {
            heap_left = vec![0; rank];
            heap_right = vec![0; rank];
            heap_coords = vec![0; rank];
            (
                heap_left.as_mut_slice(),
                heap_right.as_mut_slice(),
                heap_coords.as_mut_slice(),
            )
        };

        fill_input_strides(
            work.left_layout,
            work.destination_layout.shape(),
            left_strides,
        );
        fill_input_strides(
            work.right_layout,
            work.destination_layout.shape(),
            right_strides,
        );

        write_strided::<B, E>(work, left_strides, right_strides, coords);
    })
}

fn write_strided<B: BinaryBody, E: LaneElement>(
    work: &BinaryWork<'_, B>,
    left_strides: &[isize],
    right_strides: &[isize],
    coords: &mut [usize],
) {
    let mut offsets = Offsets {
        left: work.left_layout.byte_offset(),
        right: work.right_layout.byte_offset(),
        out: work.destination_layout.byte_offset(),
    };
    let mut walk = StridedAxes {
        shape: work.destination_layout.shape(),
        left_strides,
        right_strides,
        out_strides: work.destination_layout.byte_strides(),
        coords,
    };

    for index in 0..work.destination_layout.numel() {
        // SAFETY: broadcast strides and the odometer keep each scalar within its live layout.
        // Rank 0 alone writes the fresh dense output; all leases remain live through the join.
        unsafe {
            let left = E::Scalar::load(work.left.add(offsets.left).cast());
            let right = E::Scalar::load(work.right.add(offsets.right).cast());
            E::Scalar::run_binary(work.body, left, right)
                .store(work.destination.add(offsets.out).cast());
        }

        if index + 1 == work.destination_layout.numel() {
            break;
        }
        advance_offsets(&mut offsets, &mut walk);
    }
}

fn note_worker<B: BinaryBody>(work: &BinaryWork<'_, B>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    if work.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}

struct BinaryWork<'a, B> {
    body: B,
    left: *const u8,
    right: *const u8,
    destination: *mut u8,
    left_layout: &'a Layout,
    right_layout: &'a Layout,
    destination_layout: &'a Layout,
    isa: Option<Isa>,
    panic_after_admit: bool,
}

// SAFETY: the owner holds both input leases and the output checkout through the join.
unsafe impl<B: BinaryBody> Send for BinaryWork<'_, B> {}
// SAFETY: workers read inputs and write disjoint packed spans; strided execution is serial.
unsafe impl<B: BinaryBody> Sync for BinaryWork<'_, B> {}
