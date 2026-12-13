//! Test support: the lib test binary's only `#[global_allocator]` and its counting probe.
//!
//! [`Arm`] counts the allocation and reallocation calls the arming thread makes while it is
//! alive. The counter is thread-local: allocations made on worker threads (a parallel executor
//! team, a spawned thread) are not counted, so a probe that must cover them runs the work on a
//! caller-only path. Every request is forwarded to the system allocator.

// `#[global_allocator]` expands to a four-argument `realloc` shim that clippy attributes to the static.
#![allow(clippy::too_many_arguments)]

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static HITS: Cell<usize> = const { Cell::new(0) };
}

fn note_hit() {
    if ARMED.with(Cell::get) {
        HITS.with(|cell| cell.set(cell.get() + 1));
    }
}

/// Counts this thread's allocation calls from construction until drop.
pub(crate) struct Arm;

impl Arm {
    pub(crate) fn new() -> Self {
        HITS.with(|cell| cell.set(0));
        ARMED.with(|cell| cell.set(true));
        Self
    }

    /// Allocation and reallocation calls made by this thread since [`Arm::new`].
    pub(crate) fn hits(&self) -> usize {
        HITS.with(Cell::get)
    }
}

impl Drop for Arm {
    fn drop(&mut self) {
        ARMED.with(|cell| cell.set(false));
    }
}

struct Counting;

// SAFETY: every request is forwarded to the process allocator. The counter only observes it.
unsafe impl GlobalAlloc for Counting {
    /// # Safety
    /// `layout` is a non-zero allocation request. The pointer belongs to the caller.
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        // SAFETY: `System` allocates `layout` bytes for this caller.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            note_hit();
        }
        pointer
    }

    /// # Safety
    /// `pointer` came from this allocator with `layout`.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: AllocLayout) {
        // SAFETY: the caller owns this block and will not use it again.
        unsafe { System.dealloc(pointer, layout) }
    }

    /// # Safety
    /// `pointer` came from this allocator with `layout`. `new_size` is non-zero.
    unsafe fn realloc(&self, pointer: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        // SAFETY: `System` resizes the caller's block to `new_size`.
        let resized = unsafe { System.realloc(pointer, layout, new_size) };
        if !resized.is_null() {
            note_hit();
        }
        resized
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn the_counter_sees_this_threads_allocations_and_no_others() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static GO: AtomicBool = AtomicBool::new(false);
    static DONE: AtomicBool = AtomicBool::new(false);

    let worker = std::thread::spawn(|| {
        while !GO.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        drop(std::hint::black_box(vec![0u8; 48]));
        DONE.store(true, Ordering::Release);
    });

    let probe = Arm::new();
    drop(std::hint::black_box(vec![0u8; 48]));
    assert!(probe.hits() >= 1, "allocation counter missed a Vec");

    let before = probe.hits();
    GO.store(true, Ordering::Release);
    while !DONE.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }

    assert_eq!(
        probe.hits(),
        before,
        "worker-thread allocations are not counted"
    );

    drop(probe);
    worker.join().unwrap();
}
