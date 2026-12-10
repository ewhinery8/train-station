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

/// One quarantined candidate. A runtime keeps the first [`MAX_DIAGNOSTICS`] only.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TuningDiagnostic {
    kernel: KernelIdentity,
    configuration: ConfigurationIdentity,
    workers: u32,
    reason: QuarantineReason,
}

/// Diagnostics a runtime retains.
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

    #[inline]
    /// Kernel implementation whose candidate was quarantined.
    pub const fn kernel(&self) -> KernelIdentity {
        self.kernel
    }

    #[inline]
    /// Quarantined schedule identity.
    pub const fn configuration(&self) -> ConfigurationIdentity {
        self.configuration
    }

    #[inline]
    /// Worker count of the quarantined candidate.
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    #[inline]
    /// Correctness or execution failure that excluded the candidate.
    pub const fn reason(&self) -> QuarantineReason {
        self.reason
    }
}
