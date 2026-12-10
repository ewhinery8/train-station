//! Live reconfiguration of one owner's CPU client and tuning trial ceiling.

use crate::error::TensorError;
use crate::runtime::Runtime;
use crate::runtime::hardware::CpuExecutionOptions;

impl Runtime {
    /// Changes this owner's CPU client (shared by its forks) to `options`' worker
    /// ceiling, threading and preparation without rebuilding the runtime.
    ///
    /// The change only narrows what the executor, process and build allow and is
    /// validated like registration: `affinity` and `allowed_cpus` must equal the
    /// registered ones, and a catalog that needs library helpers refuses
    /// [`CpuThreading::CallerOnly`](crate::CpuThreading). Calls in flight finish with the
    /// teams they hold; the next call plans and admits under the new settings.
    /// CPU-dependent cached plans compiled under a different worker limit or
    /// preparation permission are not reused. Device-only compiled plans remain
    /// reusable when their effective dependencies stay valid. Held physical schedules
    /// fall back to source execution when CPU preparation is disabled or their CPU
    /// assumptions expire.
    /// Worker ceiling, threading and preparation are separate atomic settings, not
    /// a coherent snapshot. Concurrent readers may see a mix during an update;
    /// concurrent writers resolve per field. After a synchronized successful return,
    /// later calls see all its settings unless another update intervenes. Forks
    /// share changes made through either this method or the executor API.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Catalog`] inside an execution scope, for a stale registration,
    /// for options the registration cannot take, or for a provider conflict; nothing
    /// changes then.
    pub fn reconfigure_cpu_execution(
        &self,
        options: &CpuExecutionOptions,
    ) -> Result<(), TensorError> {
        self.cpu_executor()
            .reconfigure_client(self.cpu_client(), options)
    }

    /// Replaces this owner's tuning-trial worker ceiling (`None` inherits the client's
    /// limit), as [`TuningPolicy::with_trial_workers`](crate::TuningPolicy) does at build.
    ///
    /// Retained tuning records are dropped, because a key declined under the old
    /// ceiling must be reconsidered; a session already running keeps its shortlist. A
    /// fork copies the ceiling when it is made and keeps its own afterwards.
    pub fn set_trial_workers(&self, ceiling: Option<u32>) {
        self.inner.tuning.set_trial_workers(ceiling);
    }
}
