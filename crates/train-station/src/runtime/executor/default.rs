//! Weak publication keeps the default scheduler alive only while clients own it.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::thread;

use crate::error::TensorError;
use crate::runtime::executor::CpuExecutor;

static DEFAULT_EXECUTOR: AtomicPtr<Weak<CpuExecutor>> = AtomicPtr::new(ptr::null_mut());
static DEFAULT_READERS: AtomicUsize = AtomicUsize::new(0);

struct PublicationRead;

impl PublicationRead {
    fn enter() -> Self {
        DEFAULT_READERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for PublicationRead {
    fn drop(&mut self) {
        DEFAULT_READERS.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) fn process_default() -> Result<Arc<CpuExecutor>, TensorError> {
    loop {
        let reader = PublicationRead::enter();
        let existing = DEFAULT_EXECUTOR.load(Ordering::SeqCst);
        if !existing.is_null() {
            // SAFETY: the reader lease delays reclamation of this published Weak.
            if let Some(executor) = unsafe { &*existing }.upgrade() {
                return Ok(executor);
            }
        }

        let candidate = Arc::new(CpuExecutor::dormant_shared()?);
        let raw = Box::into_raw(Box::new(Arc::downgrade(&candidate)));
        let published =
            DEFAULT_EXECUTOR.compare_exchange(existing, raw, Ordering::SeqCst, Ordering::SeqCst);
        drop(reader);

        if published.is_ok() {
            // In the SeqCst order, a reader either entered before replacement
            // and delays reclamation, or loads a newer pointer. Holding the
            // lease through the CAS also prevents address reuse (ABA).
            while DEFAULT_READERS.load(Ordering::SeqCst) != 0 {
                thread::yield_now();
            }

            if !existing.is_null() {
                // SAFETY: this CAS removed existing; all its readers have left.
                drop(unsafe { Box::from_raw(existing) });
            }

            return Ok(candidate);
        }

        // SAFETY: the failed CAS never published this thread's Weak.
        drop(unsafe { Box::from_raw(raw) });
    }
}
