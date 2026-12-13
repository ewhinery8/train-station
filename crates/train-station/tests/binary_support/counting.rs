//! The counting allocator shared by the two accounting targets: every request on every thread
//! adds to `CALLS` and moves `CURRENT` and `PEAK`. Each target installs it as its one
//! `#[global_allocator]`.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

pub static CURRENT: AtomicUsize = AtomicUsize::new(0);
pub static PEAK: AtomicUsize = AtomicUsize::new(0);
pub static CALLS: AtomicUsize = AtomicUsize::new(0);

pub struct Counting;
fn grew(bytes: usize) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    let now = CURRENT.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}
// SAFETY: every request is forwarded unchanged to `System`; counters only observe it.
unsafe impl GlobalAlloc for Counting {
    /// # Safety
    /// `layout` is a nonzero allocation request owned by the caller.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded under the caller's contract.
        let pointer = unsafe { System.alloc(layout) };

        if !pointer.is_null() {
            grew(layout.size());
        }

        pointer
    }

    /// # Safety
    /// `pointer` was allocated here with `layout`.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: forwarded under the caller's contract.
        unsafe { System.dealloc(pointer, layout) }
    }

    /// # Safety
    /// `pointer` was allocated here with `layout`; `size` is nonzero.
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: forwarded under the caller's contract.
        let moved = unsafe { System.realloc(pointer, layout, size) };

        if !moved.is_null() {
            CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
            grew(size);
        }

        moved
    }
}
