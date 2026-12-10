//! Pack A and B from live layouts into contiguous micro-panels.
//!
//! Each A panel is `mr × kc` with successive K rows adjacent. Each B panel is
//! `kc × nr` the same way. Logical K is never padded into the FMA chain.

#[cfg(test)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Elements written by [`pack_b`] since the last reset. Test builds only.
#[cfg(test)]
pub(in crate::ops::matmul) static PACK_B_ELEMENTS: AtomicUsize = AtomicUsize::new(0);
/// Successful shared-panel checkouts since the last reset. Test builds only.
#[cfg(test)]
static PACK_CHECKOUTS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static PACK_OWNER: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static PACK_BUSY: AtomicUsize = AtomicUsize::new(0);

/// Live matrix pointers and byte strides for one batch.
#[derive(Clone, Copy)]
pub(crate) struct LiveMatrix {
    pub base: *const u8,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// One pack write: destination lease plus live source window of elements `T`.
#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct PackJob<T> {
    #[cfg(feature = "validation")]
    pub native: bool,
    pub dest: *mut T,
    pub live: LiveMatrix,
    /// Row0 for A, col0 for B.
    pub major0: usize,
    pub k0: usize,
    /// Mc for A, Nc for B.
    pub major_len: usize,
    pub kc: usize,
    /// Micro-panel height (A) or width (B). `major_len` is split into these.
    pub micro: usize,
}

/// Byte offset of micro-panel `index` (a multiple of `micro`) inside a tile.
#[inline]
pub(in crate::ops::matmul) const fn micro_offset(index: usize, micro: usize, kc: usize) -> usize {
    let micro = if micro == 0 { 1 } else { micro };
    (index / micro) * micro * kc
}

/// Pack A into contiguous `micro × kc` panels.
///
/// # Safety
/// `dest` holds at least the logical `major_len × kc` elements written here.
/// `live` spans initialized element starts for that window. Spare capacity after
/// the logical panel is not written and is not an FMA input.
pub(in crate::ops::matmul) unsafe fn pack_a<T: Copy>(job: PackJob<T>) {
    // SAFETY: caller proved the live window and the exclusive dest.
    unsafe { pack_panels(job, true) }
}

/// Pack B into contiguous `kc × micro` panels.
///
/// # Safety
/// Same capacity contract as [`pack_a`].
pub(in crate::ops::matmul) unsafe fn pack_b<T: Copy>(job: PackJob<T>) {
    // SAFETY: caller proved the live window and the exclusive dest.
    unsafe { pack_panels(job, false) }

    #[cfg(test)]
    {
        let elements = job.kc.saturating_mul(job.major_len);
        PACK_B_ELEMENTS.fetch_add(elements, Ordering::Relaxed);
    }
}

/// # Safety
/// Same as [`pack_a`].
unsafe fn pack_panels<T: Copy>(job: PackJob<T>, along_rows: bool) {
    let micro = job.micro.max(1);
    let mut dest = job.dest;
    let mut major = 0usize;

    while major < job.major_len {
        let width = (job.major_len - major).min(micro);
        for k in 0..job.kc {
            let line = if along_rows {
                job.live.base.wrapping_offset(
                    ((job.major0 + major) as isize).wrapping_mul(job.live.row_stride)
                        + ((job.k0 + k) as isize).wrapping_mul(job.live.col_stride),
                )
            } else {
                job.live.base.wrapping_offset(
                    ((job.k0 + k) as isize).wrapping_mul(job.live.row_stride)
                        + ((job.major0 + major) as isize).wrapping_mul(job.live.col_stride),
                )
            };

            let step = if along_rows {
                job.live.row_stride
            } else {
                job.live.col_stride
            };

            #[cfg(feature = "validation")]
            if job.native {
                // SAFETY: same admitted live lane run and exclusive pack prefix.
                if unsafe { crate::ops::shared::native_pack::copy(line, dest, (width, step)) } {
                    // SAFETY: width logical panel elements have just been initialized.
                    dest = unsafe { dest.add(width) };
                    continue;
                }
            }

            for lane in 0..width {
                let src = line.wrapping_offset((lane as isize).wrapping_mul(step));
                // SAFETY: layout-proven initialized element; dest is the exclusive pack lease.
                unsafe {
                    dest.write(src.cast::<T>().read());
                    dest = dest.add(1);
                }
            }
        }

        major += micro;
    }
}

/// Round pack byte count up to a multiple of 64 for alignment padding only.
/// Padding is never an FMA input.
#[inline]
pub(in crate::ops::matmul) const fn pack_bytes(elements: usize, element_bytes: usize) -> usize {
    let bytes = elements.saturating_mul(element_bytes);
    bytes.saturating_add(63) & !63
}

#[cfg(test)]
fn thread_key() -> u64 {
    thread_local! {
        static KEY: u8 = const { 0 };
    }
    KEY.with(|slot| std::ptr::from_ref(slot) as u64)
}

/// Exclude other matmuls, then count only the following call on this thread.
#[cfg(test)]
pub(in crate::ops::matmul) fn begin_pack_count() {
    PACK_OWNER.store(thread_key(), Ordering::Release);

    while PACK_BUSY.load(Ordering::Acquire) != 0 {
        std::thread::yield_now();
    }

    PACK_B_ELEMENTS.store(0, Ordering::Relaxed);
    PACK_CHECKOUTS.store(0, Ordering::Relaxed);
}

/// Shared-panel checkouts observed since [`begin_pack_count`].
#[cfg(test)]
pub(in crate::ops::matmul) fn pack_checkouts() -> usize {
    PACK_CHECKOUTS.load(Ordering::Relaxed)
}

/// Count one successful A/B panel checkout. Ignored unless this thread is counting.
#[cfg(test)]
pub(in crate::ops::matmul) fn note_pack_checkout() {
    if PACK_OWNER.load(Ordering::Acquire) == thread_key() {
        PACK_CHECKOUTS.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(in crate::ops::matmul) fn end_pack_count() -> usize {
    let count = PACK_B_ELEMENTS.load(Ordering::Relaxed);
    PACK_OWNER.store(0, Ordering::Release);
    count
}

#[cfg(test)]
pub(in crate::ops::matmul) fn admit_pack_count() -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            PACK_BUSY.fetch_sub(1, Ordering::Release);
        }
    }

    loop {
        let owner = PACK_OWNER.load(Ordering::Acquire);
        if owner != 0 && owner != thread_key() {
            std::thread::yield_now();
            continue;
        }

        PACK_BUSY.fetch_add(1, Ordering::AcqRel);
        let owner = PACK_OWNER.load(Ordering::Acquire);
        if owner == 0 || owner == thread_key() {
            return Guard;
        }

        PACK_BUSY.fetch_sub(1, Ordering::Release);
    }
}
