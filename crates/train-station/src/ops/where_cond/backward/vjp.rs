//! One-pass `where_cond` VJP. Both requested branches read the condition and seed once.

use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, LiveSpan, elementwise_candidates, partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_dense, elementwise_force, prefer_schedule,
    publish_checked, take_adjoint_panic,
};
use crate::ops::shared::simd::Isa;
use crate::ops::where_cond::kernels::cpu::{broadcast_strides, flat_offset};
use crate::ops::where_cond::kernels::{packed, packed::GradientBlend};
use crate::tensor::Tensor;

pub(in crate::ops::where_cond) fn select_pair(
    seed: &Tensor,
    condition: &Tensor,
) -> Result<(Tensor, Tensor), TensorError> {
    match select(seed, condition, (true, true))? {
        (Some(taken), Some(other)) => Ok((taken, other)),
        _ => unreachable!("both where branches were checked out"),
    }
}

pub(in crate::ops::where_cond) fn select_kept(
    seed: &Tensor,
    condition: &Tensor,
    keep_true: bool,
) -> Result<Tensor, TensorError> {
    let (taken, other) = select(seed, condition, (keep_true, !keep_true))?;
    match (taken, other) {
        (Some(gradient), None) | (None, Some(gradient)) => Ok(gradient),
        _ => unreachable!("the requested where branch was checked out"),
    }
}

fn select(
    seed: &Tensor,
    condition: &Tensor,
    write: (bool, bool),
) -> Result<(Option<Tensor>, Option<Tensor>), TensorError> {
    let runtime = seed.value().runtime();
    let dtype = seed.value().dtype();
    let (write_taken, write_other) = write;

    let mut taken = if write_taken {
        Some(checkout_dense(runtime, seed.shape(), dtype)?)
    } else {
        None
    };
    let mut other = if write_other {
        Some(checkout_dense(runtime, seed.shape(), dtype)?)
    } else {
        None
    };

    let numel = seed.numel();
    if numel == 0 {
        return Ok((
            taken.map(|checked| publish_checked(runtime, checked)),
            other.map(|checked| publish_checked(runtime, checked)),
        ));
    }

    let seed_lease = Value::realize(seed.value())?;
    let condition_lease = Value::realize(condition.value())?;
    let width = seed.dtype().width();

    let pointers = GradientBlend {
        seed: seed_lease
            .as_ptr()
            .wrapping_add(seed.layout().byte_offset()),
        condition: condition_lease
            .as_ptr()
            .wrapping_add(condition.layout().byte_offset()),
        taken: taken
            .as_mut()
            .map(|checked| checked.allocation.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut()),
        other: other
            .as_mut()
            .map(|checked| checked.allocation.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut()),
    };

    if packed_pair(seed.layout(), condition.layout(), width) {
        launch_packed(runtime, pointers, (numel, width))?;
    } else {
        write_broadcast(pointers, seed, condition);
    }

    drop(condition_lease);
    drop(seed_lease);

    Ok((
        taken.map(|checked| publish_checked(runtime, checked)),
        other.map(|checked| publish_checked(runtime, checked)),
    ))
}

fn packed_pair(seed: &Layout, condition: &Layout, width: usize) -> bool {
    seed.is_contiguous()
        && condition.is_contiguous()
        && seed.shape() == condition.shape()
        && seed.element_stride() == width
        && condition.element_stride() == 1
}

fn launch_packed(
    runtime: &crate::runtime::Runtime,
    pointers: GradientBlend,
    span: (usize, usize),
) -> Result<(), TensorError> {
    let (numel, width) = span;
    let isa = preferred_isa(runtime);
    let lane = isa.map(Isa::lane).unwrap_or(IsaLane::Scalar);
    let branches = usize::from(!pointers.taken.is_null()) + usize::from(!pointers.other.is_null());
    let issued = (numel as u64).saturating_mul((1 + width * (1 + branches)) as u64);
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    let schedules = elementwise_candidates(ElementwiseSpec {
        isa: lane,
        span: LiveSpan::Packed,
        numel,
        worker_limit: limit,
        flops_per_element: 0,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: width as u16,
        proposal: Proposal::SEED,
    });

    let candidates = schedules.as_slice();
    let panic_after_admit = take_adjoint_panic();

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates),
            candidates,
            forced: elementwise_force(runtime),
            kernel_name: "where_cond_adjoint_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            grant.exact_team(grant.client(), workers)?.run(|rank| {
                assert!(
                    !panic_after_admit || rank != 0,
                    "injected adjoint worker panic"
                );
                if rank >= workers {
                    return;
                }

                let range = partition_contiguous(numel, rank, workers);
                if range.0 < range.1 {
                    // SAFETY: the checkout owns each requested branch for this disjoint
                    // range, and the realized seed and condition cover the packed elements.
                    unsafe { packed::blend_gradients((isa, width), pointers, range) };
                }
            })
        },
    )
}

fn write_broadcast(pointers: GradientBlend, seed: &Tensor, condition: &Tensor) {
    let shape = seed.shape();
    let seed_strides = broadcast_strides(seed.layout(), shape);
    let condition_strides = broadcast_strides(condition.layout(), shape);
    let width = seed.dtype().width();
    let seed_base = seed.layout().byte_offset();
    let condition_base = condition.layout().byte_offset();
    let seed_origin = pointers.seed.wrapping_sub(seed_base);
    let condition_origin = pointers.condition.wrapping_sub(condition_base);

    for index in 0..seed.numel() {
        let condition_offset = flat_offset(shape, &condition_strides, condition_base, index);

        // SAFETY: broadcast offsets address initialized inputs. Each index owns its output
        // element. Zero bytes are positive zero; unselected seeds are copied or skipped, not
        // combined arithmetically.
        unsafe {
            let selected = condition_origin.add(condition_offset).read() != 0;
            let copy_taken = !pointers.taken.is_null() && selected;
            let copy_other = !pointers.other.is_null() && !selected;

            if copy_taken || copy_other {
                let offset = flat_offset(shape, &seed_strides, seed_base, index);
                let source = seed_origin.add(offset);
                if copy_taken {
                    std::ptr::copy_nonoverlapping(source, pointers.taken.add(index * width), width);
                }
                if copy_other {
                    std::ptr::copy_nonoverlapping(source, pointers.other.add(index * width), width);
                }
            }

            if !pointers.taken.is_null() && !selected {
                std::ptr::write_bytes(pointers.taken.add(index * width), 0, width);
            }
            if !pointers.other.is_null() && selected {
                std::ptr::write_bytes(pointers.other.add(index * width), 0, width);
            }
        }
    }
}
