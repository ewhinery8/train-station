//! The loop over one packed line of a column write: the index, source and target
//! elements are adjacent in memory and the line is walked in ascending order.

use crate::dtype::Element;

use super::column_walk::Combine;
use super::index_lines::out_of_range;

/// Entries whose indices and sources are read before any is written.
const BATCH: usize = 8;

/// Entries ahead of the stores whose target lines a prefetching write requests.
const PREFETCH_AHEAD: usize = 32;

/// Targets of at least this many bytes are prefetched (the first level of cache holds less).
const PREFETCH_MIN_BYTES: usize = 32 * 1024;

/// Requests the cache line at `address` for a coming store. An address outside any
/// mapping is ignored by the instruction.
#[inline(always)]
fn prefetch_for_store(address: *const u8) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // SAFETY: PREFETCH never faults and does not access the address architecturally.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::{_MM_HINT_T0, _mm_prefetch};
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch(address.cast::<i8>(), _MM_HINT_T0);
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = address;
    }
}

/// Writes one line whose index, source and target elements are all adjacent in
/// memory, in ascending order. Returns the first entry whose index is outside `0..bound`.
///
/// A batch of [`BATCH`] entries loads its indices and sources first, checks the
/// indices, then stores in order: the loads of a batch never wait behind the
/// stores of the one before (a store to a random slot delays any load whose low
/// address bits it shares), and a batch holding a bad index is left to the
/// scalar loop, which writes the entries before it and names the first bad one.
///
/// # Safety
///
/// `operands.0` addresses `line` initialized indices of type `I` and `.1` `line` initialized
/// source elements; `target` addresses an exclusively owned line holding `bound`
/// elements.
#[inline(always)]
pub(super) unsafe fn write_packed_line<M: Combine, I: Element + Into<i64>>(
    operands: (*const u8, *const u8),
    target: *mut u8,
    extent: (usize, usize),
) -> Option<usize> {
    let (index, source) = operands;
    let (line, bound) = extent;
    let (index, source) = (index.cast::<I>(), source.cast::<M::Item>());
    let target = target.cast::<M::Item>();

    let prefetch = M::PREFETCH && bound * M::WIDTH >= PREFETCH_MIN_BYTES;
    let mut entry = 0;
    while entry + BATCH <= line {
        if prefetch && entry + PREFETCH_AHEAD + BATCH <= line {
            for lane in 0..BATCH {
                // SAFETY: the entries lie inside the line; the address is only requested.
                let ahead: i64 =
                    unsafe { index.add(entry + PREFETCH_AHEAD + lane).read_unaligned() }.into();
                prefetch_for_store(target.wrapping_add(ahead as usize).cast::<u8>());
            }
        }

        // SAFETY: the batch lies inside the line.
        let (values, items) = unsafe {
            (
                std::array::from_fn::<I, BATCH, _>(|lane| index.add(entry + lane).read_unaligned()),
                std::array::from_fn::<M::Item, BATCH, _>(|lane| {
                    source.add(entry + lane).read_unaligned()
                }),
            )
        };

        if values
            .iter()
            .any(|&value| out_of_range(value.into(), bound))
        {
            break;
        }

        for lane in 0..BATCH {
            // SAFETY: every value of the batch is in `0..bound`.
            unsafe {
                M::store(
                    &raw const items[lane],
                    target.add(values[lane].into() as usize),
                )
            };
        }

        entry += BATCH;
    }

    while entry < line {
        // SAFETY: forwarded from the caller.
        let value: i64 = unsafe { index.add(entry).read_unaligned() }.into();
        if out_of_range(value, bound) {
            return Some(entry);
        }

        // SAFETY: `value` is in `0..bound`.
        unsafe { M::store(source.add(entry), target.add(value as usize)) };
        entry += 1;
    }

    None
}
