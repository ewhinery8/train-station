//! Bounded diagnostics for candidates a session quarantined.

use crate::kernel::{ConfigurationIdentity, KernelConfiguration, KernelIdentity};

/// Why a candidate was quarantined.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum QuarantineReason {
    /// The candidate's output differed bitwise from the reference output.
    WrongBits,
    /// The candidate returned an error or panicked.
    Failed,
}

/// A candidate that tuning quarantined. A runtime keeps only the first [`MAX_DIAGNOSTICS`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TuningDiagnostic {
    kernel: KernelIdentity,
    configuration: ConfigurationIdentity,
    workers: u32,
    reason: QuarantineReason,
}

/// Number of diagnostics a runtime retains.
pub const MAX_DIAGNOSTICS: usize = 8;

impl TuningDiagnostic {
    #[inline]
    pub(crate) const fn new(
        kernel: KernelIdentity,
        configuration: KernelConfiguration,
        reason: QuarantineReason,
    ) -> Self {
        Self {
            kernel,
            configuration: configuration.identity(),
            workers: configuration.workers(),
            reason,
        }
    }

    /// Kernel implementation whose candidate was quarantined.
    #[inline]
    pub const fn kernel(&self) -> KernelIdentity {
        self.kernel
    }

    /// Schedule of the quarantined candidate.
    #[inline]
    pub const fn configuration(&self) -> ConfigurationIdentity {
        self.configuration
    }

    /// Worker count of the quarantined candidate.
    #[inline]
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    /// Why the candidate was excluded.
    #[inline]
    pub const fn reason(&self) -> QuarantineReason {
        self.reason
    }
}
