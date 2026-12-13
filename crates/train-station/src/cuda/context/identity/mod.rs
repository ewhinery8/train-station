//! Process-local context identity allocation, independent of diagnostic labels.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::TensorError;

static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_instance() -> Result<u64, TensorError> {
    reserve(&NEXT_INSTANCE)
}

fn reserve(next: &AtomicU64) -> Result<u64, TensorError> {
    next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |instance| {
        instance.checked_add(1)
    })
    .map_err(|_| crate::cuda::error("CUDA context identities exhausted"))
}

#[cfg(test)]
mod tests;
