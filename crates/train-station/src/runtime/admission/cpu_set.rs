//! Lossless OS CPU IDs held immutable by a client-generation lease.

use crate::runtime::admission::clients::ClientSlot;
use crate::runtime::admission::lease::undo_lease;
use crate::runtime::admission::{Admission, ClientId};

pub(in crate::runtime) struct CpuSetLease<'a> {
    slot: Option<&'a ClientSlot>,
    generation: u64,
    allowed: Option<&'a [u32]>,
}

impl<'a> CpuSetLease<'a> {
    pub(super) fn new(admission: &'a Admission, client: ClientId) -> Self {
        if !admission.try_retain(client) {
            return Self {
                slot: None,
                generation: client.generation(),
                allowed: Some(&[]),
            };
        }

        let slot = admission
            .slot_at(client.index())
            .expect("retained client slot");
        // SAFETY: the retained generation prevents replacement of this list until
        // Drop releases the lease, including concurrent owner release and slot reuse.
        let allowed = unsafe { (&*slot.cpu_ids.get()).as_deref() };

        Self {
            slot: Some(slot),
            generation: client.generation(),
            allowed,
        }
    }

    #[inline]
    pub(in crate::runtime) fn contains(&self, cpu: u32) -> bool {
        self.allowed
            .is_none_or(|cpus| cpus.binary_search(&cpu).is_ok())
    }

    #[inline]
    pub(in crate::runtime) fn matches(&self, allowed: Option<&[u32]>) -> bool {
        self.slot.is_some() && self.allowed == allowed
    }

    #[inline]
    pub(in crate::runtime) fn allows_all(&self, live: &[u32]) -> bool {
        !live.is_empty() && live.iter().all(|&cpu| self.contains(cpu))
    }
}

impl Drop for CpuSetLease<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            undo_lease(slot, self.generation);
        }
    }
}
