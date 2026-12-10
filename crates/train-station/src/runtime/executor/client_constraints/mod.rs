//! Immutable runtime ownership and provider requirements, keyed by slot generation.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use crate::runtime::ClientId;
use crate::runtime::admission::clients::CLIENT_CHUNK;

const RUNTIME_OWNED: u64 = 1;
const REQUIRES_HELPERS: u64 = 2;

/// Cold client-management metadata. Admission never traverses this slab.
/// Chunks follow the admission slab's high-water slot count and live with it.
#[derive(Debug)]
pub(in crate::runtime::executor) struct ClientConstraints {
    head: ConstraintChunk,
}

#[derive(Debug)]
struct ConstraintChunk {
    slots: [AtomicU64; CLIENT_CHUNK],
    next: AtomicPtr<ConstraintChunk>,
}

impl ClientConstraints {
    pub(in crate::runtime::executor) const fn new() -> Self {
        Self {
            head: ConstraintChunk::new(),
        }
    }

    /// The runtime has not published this fresh registration yet. Forks reuse it.
    pub(in crate::runtime::executor) fn install(&self, client: ClientId, requires_helpers: bool) {
        let mut chunk = &self.head;
        let mut index = client.index() as usize;

        while index >= CLIENT_CHUNK {
            chunk = chunk.append();
            index -= CLIENT_CHUNK;
        }

        // Admission generations are 32 bits. Reuse replaces this word before the
        // new runtime is published; independent reuse mismatches the old generation.
        let flags = RUNTIME_OWNED
            | if requires_helpers {
                REQUIRES_HELPERS
            } else {
                0
            };

        chunk.slots[index].store((client.generation() << 2) | flags, Ordering::Release);
    }

    #[inline]
    pub(in crate::runtime::executor) fn runtime_owned(&self, client: ClientId) -> bool {
        self.flags(client) & RUNTIME_OWNED != 0
    }

    #[inline]
    pub(in crate::runtime::executor) fn requires_helpers(&self, client: ClientId) -> bool {
        self.flags(client) & REQUIRES_HELPERS != 0
    }

    #[inline]
    fn flags(&self, client: ClientId) -> u64 {
        let Some(slot) = self.slot(client.index()) else {
            return 0;
        };
        let word = slot.load(Ordering::Acquire);
        if word >> 2 == client.generation() {
            word & (RUNTIME_OWNED | REQUIRES_HELPERS)
        } else {
            0
        }
    }

    fn slot(&self, index: u32) -> Option<&AtomicU64> {
        let mut chunk = &self.head;
        let mut index = index as usize;

        while index >= CLIENT_CHUNK {
            let next = chunk.next.load(Ordering::Acquire);
            if next.is_null() {
                return None;
            }
            // SAFETY: chunks are append-only and retained until executor destruction.
            chunk = unsafe { &*next };
            index -= CLIENT_CHUNK;
        }

        Some(&chunk.slots[index])
    }
}

impl ConstraintChunk {
    const fn new() -> Self {
        Self {
            slots: [const { AtomicU64::new(0) }; CLIENT_CHUNK],
            next: AtomicPtr::new(ptr::null_mut()),
        }
    }

    fn append(&self) -> &Self {
        let next = self.next.load(Ordering::Acquire);
        if !next.is_null() {
            // SAFETY: chunks are append-only and retained until executor destruction.
            return unsafe { &*next };
        }

        let fresh = Box::into_raw(Box::new(Self::new()));
        match self.next.compare_exchange(
            ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                // SAFETY: this thread published the initialized chunk, retained by the slab.
                unsafe { &*fresh }
            }
            Err(winner) => {
                // SAFETY: the losing unpublished allocation belongs to this thread alone.
                drop(unsafe { Box::from_raw(fresh) });
                // SAFETY: the winning initialized chunk remains live with the executor.
                unsafe { &*winner }
            }
        }
    }
}

impl Drop for ClientConstraints {
    fn drop(&mut self) {
        let mut next = *self.head.next.get_mut();
        while !next.is_null() {
            // SAFETY: executor destruction excludes all users; each chunk is detached once.
            let mut chunk = unsafe { Box::from_raw(next) };
            next = *chunk.next.get_mut();
        }
    }
}

#[cfg(test)]
mod tests;
