//! Packed lease word of a client slot: generation in the high 32 bits, lease count in the low 32.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::runtime::admission::clients::ClientSlot;

/// Zero is the home convention; `usize::MAX` permanently closes the issuer.
pub(super) fn claim_executor_key(next: &AtomicUsize) -> Option<usize> {
    let mut key = next.load(Ordering::Relaxed);

    loop {
        let following = key.checked_add(1)?;
        match next.compare_exchange_weak(key, following, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(key),
            Err(current) => key = current,
        }
    }
}

pub(super) fn claim_generation(slot: &ClientSlot) -> Option<u64> {
    let word = slot.leases.load(Ordering::SeqCst);
    if lease_count(word) != 0 {
        return None;
    }

    // The packed generation is 32 bits. Wrapping back to 1 would alias a stale id.
    let generation = next_generation(lease_generation(word))?;

    slot.leases
        .compare_exchange(
            word,
            lease_word(generation, 0),
            Ordering::SeqCst,
            Ordering::SeqCst,
        )
        .ok()
        .map(|_| generation)
}

pub(super) fn undo_lease(slot: &ClientSlot, generation: u64) {
    loop {
        let word = slot.leases.load(Ordering::SeqCst);
        if lease_generation(word) != generation {
            return;
        }

        let count = lease_count(word);
        if count == 0 {
            return;
        }

        let previous = lease_word(generation, count - 1);
        if slot
            .leases
            .compare_exchange(word, previous, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return;
        }
    }
}

fn next_generation(generation: u64) -> Option<u64> {
    if generation >= 0xffff_ffff {
        None
    } else {
        Some(generation + 1)
    }
}

pub(super) fn lease_word(generation: u64, count: u32) -> u64 {
    (generation << 32) | u64::from(count)
}

pub(super) fn lease_generation(word: u64) -> u64 {
    word >> 32
}

pub(super) fn lease_count(word: u64) -> u32 {
    word as u32
}

#[cfg(test)]
mod tests;
