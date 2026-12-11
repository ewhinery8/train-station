//! Public client management and runtime-owned registration constraints.

use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::ClientBind;
use crate::runtime::executor::{ClientId, CpuExecutor, stale_client_registration};
use crate::runtime::hardware::{AffinityPolicy, CpuExecutionOptions};

impl CpuExecutor {
    /// Registers a client with its own options and returns its id; release it with
    /// [`Self::unregister_client`].
    ///
    /// Workers share the executor's placement policy, so an unpinned client requires an
    /// unpinned executor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if the options are invalid, no client slot is free, or an
    /// unpinned client is registered on an executor whose affinity is `Automatic` or
    /// `Required`.
    pub fn register_client(&self, options: CpuExecutionOptions) -> Result<ClientId, TensorError> {
        if options.affinity() == AffinityPolicy::Unpinned
            && self.options().affinity() != AffinityPolicy::Unpinned
        {
            return Err(TensorError::catalog(
                "an unpinned CPU client requires an unpinned executor",
            ));
        }

        let snapshot = self.inner.load_profile();
        self.inner.admission.register(ClientBind {
            options: &options,
            profile: snapshot.profile(),
            cap: self.worker_capacity(),
        })
    }

    /// Changes a registered client's worker ceiling, threading and preparation without
    /// re-registering it.
    ///
    /// Grants already issued keep their teams; later admissions see the new settings, which
    /// only narrow what the executor and process allow. Forks of a runtime share these
    /// settings, and the provider constraints of [`Runtime`](crate::Runtime) apply.
    ///
    /// Worker ceiling, threading and preparation are published separately. Concurrent readers
    /// may observe a mix of old and new fields, and racing writers resolve independently per
    /// field. After a synchronized successful return, later calls see all its settings unless
    /// another update intervenes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`], leaving the client unchanged, if called inside an execution
    /// scope, the client is stale or is the home client, `affinity` or `allowed_cpus` differ
    /// from the registration, the options are invalid, or an installed provider requires
    /// library helpers that the new threading forbids.
    pub fn reconfigure_client(
        &self,
        client: ClientId,
        options: &CpuExecutionOptions,
    ) -> Result<(), TensorError> {
        Self::check_reconfiguration()?;
        if client.index() == 0 {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "home CPU client follows the executor's options",
            ));
        }

        if self.inner.client_constraints.requires_helpers(client)
            && !options.threading().permits_library_helpers()
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "an installed provider requires library helpers that this client or build does not allow",
            ));
        }

        let snapshot = self.inner.load_profile();
        self.inner.admission.reconfigure(
            client,
            ClientBind {
                options,
                profile: snapshot.profile(),
                cap: self.worker_capacity(),
            },
        )
    }

    /// Counts changes of the client's preparation setting; plan caches retire on it.
    #[inline]
    pub(crate) fn client_preparation_epoch(&self, client: ClientId) -> u64 {
        self.inner.admission.client_preparation_epoch(client)
    }

    /// Releases a client registered with [`Self::register_client`].
    ///
    /// Runtime registrations are released when the last runtime or fork is dropped.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if `client` is the home client, is owned by a runtime, or is
    /// stale.
    pub fn unregister_client(&self, client: ClientId) -> Result<(), TensorError> {
        if client.index() == 0 {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "home CPU client registration cannot be released",
            ));
        }

        if self.inner.client_constraints.runtime_owned(client) {
            return Err(TensorError::catalog(
                "runtime-owned CPU client registration cannot be released through the executor",
            ));
        }

        if self.inner.admission.release_owner(client) {
            Ok(())
        } else {
            Err(stale_client_registration())
        }
    }

    pub(crate) fn release_client(&self, client: ClientId) {
        let _ = self.inner.admission.release_owner(client);
    }

    /// Called before a fresh runtime registration becomes publicly accessible.
    pub(in crate::runtime) fn protect_runtime_client(
        &self,
        client: ClientId,
        requires_helpers: bool,
    ) {
        self.inner
            .client_constraints
            .install(client, requires_helpers);
    }

    /// Worker ceiling in effect for `client`, counting the calling thread; zero for a stale client.
    #[inline]
    pub fn client_worker_limit(&self, client: ClientId) -> usize {
        self.inner.admission.client_workers(client)
    }

    /// Whether the client may plan prepared operand representations
    /// ([`CpuPreparation`](crate::CpuPreparation)).
    #[inline]
    pub fn client_prepares(&self, client: ClientId) -> bool {
        self.inner.admission.client_prepares(client)
    }
}
