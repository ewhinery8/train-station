//! Optional GEMM panel acquisition before any output write or team launch.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, PackingChoice};
use crate::memory::{Allocation, AllocationRequest};

use super::Schedule;
use crate::ops::{matmul::kernels::microkernel::GemmElement, matmul::kernels::pack::pack_bytes};

/// Bytes between the right windows of successive workers when each packs its own, and
/// zero when the team shares one window.
#[inline]
pub(in crate::ops::matmul) fn private_window_bytes<T: GemmElement>(
    schedule: Schedule<T>,
    workers: usize,
) -> usize {
    if schedule.packing == PackingChoice::PrivatePanel && workers > 1 {
        pack_bytes(schedule.kc.saturating_mul(schedule.nc), T::BYTES)
    } else {
        0
    }
}

/// The left blocks of every worker and the right window, or every worker's right window
/// when the schedule's panels are private. `None` when the schedule packs nothing or the
/// pool cannot hold the pair; the caller then reads the operands where they lie.
pub(in crate::ops::matmul) fn checkout_packs<T: GemmElement>(
    call: &KernelCall<'_>,
    schedule: Schedule<T>,
    workers: usize,
) -> Result<Option<(Allocation, Allocation)>, TensorError> {
    if schedule.packing == PackingChoice::Direct {
        return Ok(None);
    }

    let Some(pool) = call.pool() else {
        return Ok(None);
    };
    let Some(device) = call.device() else {
        return Ok(None);
    };

    let a_elems = schedule
        .mc
        .saturating_mul(schedule.kc)
        .saturating_mul(workers);
    let b_elems = schedule.kc.saturating_mul(schedule.nc);
    let a_bytes = pack_bytes(a_elems, T::BYTES);
    // One window, and one more for each further worker of a team with private panels.
    // The schedule's declared scratch uses the same counts.
    let others = private_window_bytes(schedule, workers).saturating_mul(workers.saturating_sub(1));
    let b_bytes = pack_bytes(b_elems, T::BYTES).saturating_add(others);

    debug_assert_eq!(
        (a_bytes as u64).saturating_add(b_bytes as u64),
        crate::kernel::gemm_scratch_bytes_for(
            (schedule.mc as u64, schedule.kc as u64, schedule.nc as u64),
            (workers as u32, T::BYTES as u64),
        )
        .saturating_add(others as u64)
    );

    let locality = call
        .grant()
        .map_or(crate::memory::NumaLocation::Unknown, |grant| {
            grant.numa_location()
        });

    let packed_a = match pool.checkout_preferred(
        &AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: a_bytes,
            alignment: 64,
            device,
        },
        locality,
    ) {
        Ok(allocation) => allocation,
        Err(error) if error.kind() == ErrorKind::Allocation => return Ok(None),
        Err(error) => return Err(error),
    };

    let packed_b = match pool.checkout_preferred(
        &AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: b_bytes,
            alignment: 64,
            device,
        },
        locality,
    ) {
        Ok(allocation) => allocation,
        // No output has been written. Drop the first panel and use the same
        // microkernel on live strides when the optional pair cannot fit.
        Err(error) if error.kind() == ErrorKind::Allocation => return Ok(None),
        Err(error) => return Err(error),
    };

    #[cfg(test)]
    crate::ops::matmul::kernels::pack::note_pack_checkout();

    Ok(Some((packed_a, packed_b)))
}
