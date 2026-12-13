//! Runtimes, devices, providers, CPU execution and tuning.
//!
//! [`Runtime`] and [`RuntimeBuilder`], the device and provider contracts ([`Device`],
//! [`Provider`]), CPU threading options ([`CpuExecutionOptions`]), hardware facts, deferral
//! policy and tuning policy ([`TuningPolicy`]).

mod admission;
mod admission_reconfigure;
mod builder;
mod builtin;
mod catalog;
mod device;
mod submission;
pub(crate) use submission::SubmissionPermit;
pub use submission::{Completion, EventId, StreamId, Submission, SubmissionResources};
mod deferral;
pub use deferral::DeferralGuard;
pub use deferral::diagnostics::DeferralDiagnostics;
pub use deferral::policy::DeferralPolicy;
mod dispatch_trace;
mod executor;
mod hardware;
mod owner;
mod provider;
mod reconfigure;
mod retention;
#[cfg(test)]
pub(crate) mod tests;
mod tuning;
#[cfg(feature = "validation")]
mod validation;

pub use crate::ops::shared::simd::CpuFeatures;
pub(crate) use admission::in_cpu_worker;
pub(crate) use builder::catalog_index;
pub use builder::{BuiltinCpuProvider, Provider, RuntimeBuilder};
pub use catalog::Catalog;
pub use device::{
    AllocationHandle, CPU_DEVICE, CatalogDeviceId, CpuDevice, Device, DeviceIdentity,
    DeviceInstance, DeviceMemory, MemoryDomain, MemoryKind, ReleaseConfirmation,
};
pub(crate) use device::{DeviceLabel, DeviceReleaseObservation};
pub use executor::{
    AdmissionPriority, AdmissionRequest, ClientId, CpuExecutor, ExecutionGrant, ScopedNumeric,
    TeamGrant,
};
pub use hardware::{
    AffinityPolicy, CacheGroup, ClassTopology, CoreClass, CorePlacement, CpuExecutionOptions,
    CpuPreparation, CpuQuota, CpuThreading, FactProvenance, HardwareProfile, HardwareSnapshot,
    MAX_WORKER_CLASSES, PinningSupport, PlacementClass, PlacementPreference, WorkerClasses,
};
use owner::RuntimeInner;
pub use owner::{Runtime, default_runtime};
pub use provider::ProviderIdentity;
#[cfg(test)]
pub(crate) use tests::numeric_affinity::note_numeric_affinity;
#[cfg(all(test, feature = "parallel"))]
pub(crate) use tests::numeric_affinity::{numeric_affinity, reset_numeric_affinity};
use tuning::TuningState;
#[cfg(test)]
pub(crate) use tuning::after_trial;
pub(crate) use tuning::{
    Barren, Call, Candidate, Counter, Follow, Frame, KeyCache, Kind, Order, Proposed, Residency,
    Resolution, Subject, TiledCase,
};
pub use tuning::{
    CatalogRevision, HardwareFingerprint, ImportOutcome, ImportReport, MAX_DIAGNOSTICS,
    MAX_TUNING_CANDIDATES, Payback, PreparationOutcome, PreparationReport, QuarantineReason, Rigor,
    TuningDecline, TuningDiagnostic, TuningMode, TuningPolicy, TuningStats,
};

#[cfg(feature = "validation")]
pub use hardware::CpuidCacheFact;
