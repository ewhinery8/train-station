//! Scoped backing reservations, refunded unless installed as owned backing.

use crate::memory::policy::PoolAccounts;

/// Stack guard for a backing reservation. Drop releases it unless disarmed.
pub(in crate::memory) struct ReservationGuard<'a> {
    accounts: &'a PoolAccounts,
    bytes: usize,
    armed: bool,
}

impl<'a> ReservationGuard<'a> {
    pub(super) fn armed(accounts: &'a PoolAccounts, bytes: usize) -> Self {
        Self {
            accounts,
            bytes,
            armed: true,
        }
    }

    #[inline]
    pub(in crate::memory) const fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub(in crate::memory) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReservationGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.accounts.release_reservation(self.bytes);
        }
    }
}
