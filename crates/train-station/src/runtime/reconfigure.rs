//! Live reconfiguration of one owner's CPU client and tuning trial ceiling.

use crate::error::TensorError;
use crate::runtime::{Runtime, hardware::CpuExecutionOptions};

impl Runtime {
    /// Changes this runtime's CPU client to `options`' worker ceiling, threading and
    /// preparation without rebuilding the runtime; forks share the change.
    ///
    /// The change only narrows what the executor, process and build allow. `affinity` and
    /// `allowed_cpus` must equal the registered ones, and a catalog that needs library helpers
    /// refuses [`CpuThreading::CallerOnly`](crate::runtime::CpuThreading::CallerOnly). Calls in
    /// flight finish with the teams they hold; the next call plans and admits under the new
    /// settings. Cached plans that depend on the previous worker limit or preparation permission
    /// are not reused.
    ///
    /// Worker ceiling, threading and preparation are separate atomic settings, not a coherent
    /// snapshot: concurrent readers may see a mix during an update, and concurrent writers
    /// resolve per field. After a synchronized successful return, later calls see all its
    /// settings unless another update intervenes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) inside an execution scope, for a
    /// stale registration, for options the registration cannot take, or for a provider
    /// conflict. Nothing changes then.
    pub fn reconfigure_cpu_execution(
        &self,
        options: &CpuExecutionOptions,
    ) -> Result<(), TensorError> {
        self.cpu_executor()
            .reconfigure_client(self.cpu_client(), options)
    }

    /// Replaces this runtime's tuning-trial worker ceiling (`None` inherits the client's
    /// limit), as
    /// [`TuningPolicy::with_trial_workers`](crate::runtime::TuningPolicy::with_trial_workers) does
    /// at build.
    ///
    /// Retained tuning records are dropped so that keys declined under the old ceiling are
    /// reconsidered; a session already running keeps its shortlist. A fork copies the ceiling
    /// when it is made and keeps its own afterwards.
    pub fn set_trial_workers(&self, ceiling: Option<u32>) {
        self.inner.tuning.set_trial_workers(ceiling);
    }
}
