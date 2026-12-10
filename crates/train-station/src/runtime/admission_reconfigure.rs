//! Live changes to a registered client's worker ceiling, threading and preparation.

use std::sync::atomic::Ordering;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::clients::{ClientBind, client_workers};
use crate::runtime::admission::{Admission, ClientId};

impl Admission {
    /// Changes the stored `max_workers`, `threading` and `preparation` of a registered
    /// client; every other setting must equal the registration's.
    ///
    /// The slot is pinned with a lease so a stale id cannot write into a reused slot.
    /// Grants already issued keep their teams and each setting is one atomic store, so
    /// in-flight work is never revoked. Readers racing an update can observe mixed
    /// settings; two racing reconfigurations resolve per setting, last writer wins.
    pub(super) fn reconfigure(
        &self,
        client: ClientId,
        bind: ClientBind<'_>,
    ) -> Result<(), TensorError> {
        let workers = client_workers(bind.options, bind.profile, bind.cap)?;
        if !self.try_retain(client) {
            return Err(stale_client());
        }

        let slot = self.slot_at(client.index()).expect("retained client slot");

        let same_mask = self.cpu_mask(client).matches(bind.options.allowed_cpus());
        if !same_mask || self.client_affinity(client) != bind.options.affinity() {
            self.release_lease(client);
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "CPU affinity and allowed CPUs are fixed at registration",
            ));
        }

        slot.max_workers.store(workers, Ordering::Release);
        slot.threading
            .store(bind.options.threading() as u8, Ordering::Release);

        let preparation = bind.options.preparation() as u8;
        if slot.preparation.swap(preparation, Ordering::AcqRel) != preparation {
            slot.preparation_epoch.fetch_add(1, Ordering::AcqRel);
        }
        self.release_lease(client);

        Ok(())
    }

    /// Changes whenever the client's preparation setting does; zero for a stale client.
    pub(super) fn client_preparation_epoch(&self, client: ClientId) -> u64 {
        self.slot(client)
            .map_or(0, |slot| slot.preparation_epoch.load(Ordering::Acquire))
    }
}

fn stale_client() -> TensorError {
    TensorError::new(
        ErrorKind::Catalog,
        "CPU client registration is stale or belongs to another executor",
    )
}
