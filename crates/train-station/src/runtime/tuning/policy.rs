//! Checked tuning policy: finite budgets for bounded autotuning.
//!
//! Every default is a provisional starting point with the rationale beside it.
//! None is claimed optimal; a measured result may move any of them.

use std::time::Duration;

use crate::error::{ErrorKind, TensorError};

/// Which tuning behaviour a runtime allows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum TuningMode {
    /// Analytical selection only. No trial is ever started.
    Disabled,
    /// Repeated, profitable, replay-safe calls are tuned within the budgets.
    #[default]
    Automatic,
    /// Only explicit preparation starts trials.
    Explicit,
}

/// How much evidence a tuning session collects.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Rigor {
    /// Analytical choice only: zero trial runs.
    Estimate,
    /// A bounded, analytically pruned shortlist.
    #[default]
    Measure,
    /// Every legal enumerated candidate, still bounded by the budgets.
    Exhaustive,
}

/// Finite tuning budgets and thresholds. Validated by `RuntimeBuilder::build`.
///
/// Rationale for the defaults: the work gate and `minimum_reuse` keep one-shot and tiny
/// calls free (the byte gate is eight times higher when the analytical schedule is
/// already serial, because such a call can gain no team and the table lookup would be a
/// visible share of a call a few microseconds long); the 20 ms session and 1 s owner
/// budgets bound added latency to one perceptible stall and a fixed lifetime total;
/// the pair counts give a median and
/// a spread from at most `candidates * 2 * (1 + measured_pairs) + confirmation` runs;
/// retention is a fixed number of `Copy` records; cooldown and stale settings stop a
/// noisy host from retuning every call.
///
/// `minimum_reuse` accepts `1..=255`, the saturating admission sketch's range.
/// Sightings share fingerprint buckets and age periodically; this is a recurrence
/// estimate, not an exact per-key count. Explicit preparation bypasses this gate;
/// Disabled never starts trials. Invalid thresholds are rejected in every mode.
///
/// `trial_workers` is an optional ceiling on the team of a tuning trial, inherited from
/// the client's own limit when `None`. It only narrows: the client limit, caller-only
/// threading and capacity still bound it, and zero clamps to one worker like
/// `CpuExecutionOptions::with_max_workers(0)`. A schedule above it is never a candidate;
/// when the analytical incumbent itself is above it, no trial can time the baseline, so
/// the call stays analytical.
///
/// `scratch_bytes` bounds the checked private output working sets before reference
/// execution. Compiled definitions conservatively count all source output spans,
/// the retained comparison reference and, on devices, pinned and host observation
/// backing, including the pool's current size-class and host allocator charges.
/// Kernel workspace and cached backing retain the pool's own limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TuningPolicy {
    mode: TuningMode,
    rigor: Rigor,
    minimum_reuse: u32,
    gate_issued_bytes: u64,
    gate_flops: u64,
    candidates: u16,
    exhaustive_candidates: u16,
    warmup_pairs: u16,
    measured_pairs: u16,
    confirmation_pairs: u16,
    noise_margin_permille: u16,
    trial_ceiling: Duration,
    session_budget: Duration,
    owner_budget: Duration,
    prepare_budget: Duration,
    trial_workers: Option<u32>,
    scratch_bytes: u64,
    record_entries: u32,
    record_bytes: u64,
    bucket_entries: u32,
    cooldown_calls: u32,
    stale_period: u32,
    stale_window: u16,
    stale_margin_permille: u16,
}

/// Largest per-session candidate count: eight proposal pages of eight.
pub const MAX_TUNING_CANDIDATES: u16 = 64;
/// Largest pair count of any phase.
const MAX_PAIRS: u16 = 64;
const MAX_PERMILLE: u16 = 10_000;

impl TuningPolicy {
    /// Provisional defaults described on the type.
    pub const DEFAULT: Self = Self {
        mode: TuningMode::Automatic,
        rigor: Rigor::Measure,
        minimum_reuse: 8,
        gate_issued_bytes: 128 * 1024,
        gate_flops: 2 * 1024 * 1024,
        candidates: 6,
        exhaustive_candidates: 24,
        warmup_pairs: 1,
        measured_pairs: 5,
        confirmation_pairs: 3,
        noise_margin_permille: 50,
        trial_ceiling: Duration::from_millis(2),
        session_budget: Duration::from_millis(20),
        owner_budget: Duration::from_secs(1),
        prepare_budget: Duration::from_millis(250),
        trial_workers: None,
        scratch_bytes: 16 * 1024 * 1024,
        record_entries: 512,
        record_bytes: 256 * 1024,
        bucket_entries: 64,
        cooldown_calls: 4096,
        stale_period: 256,
        stale_window: 4,
        stale_margin_permille: 500,
    };

    #[inline]
    /// Uses the default bounded automatic tuning policy.
    pub const fn new() -> Self {
        Self::DEFAULT
    }

    /// Checks every field once. `RuntimeBuilder::build` calls this.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] naming the first inconsistent setting.
    pub fn validate(&self) -> Result<(), TensorError> {
        self.validate_search()?;
        self.validate_budgets()?;
        self.validate_retention()
    }

    /// `limit` narrowed by the trial ceiling: at least one, never above `limit`.
    #[inline]
    pub(crate) const fn trial_limit(&self, limit: u32) -> u32 {
        match self.trial_workers {
            Some(ceiling) if ceiling < limit => {
                if ceiling == 0 {
                    1
                } else {
                    ceiling
                }
            }
            _ => limit,
        }
    }

    fn validate_search(&self) -> Result<(), TensorError> {
        if self.minimum_reuse == 0 || self.minimum_reuse > u32::from(u8::MAX) {
            return Err(invalid("tuning minimum reuse must be in 1..=255"));
        }
        if self.gate_issued_bytes == 0 || self.gate_flops == 0 {
            return Err(invalid("tuning work gates must be nonzero"));
        }
        if self.candidates == 0 || self.candidates > self.exhaustive_candidates {
            return Err(invalid(
                "tuning candidates must be in 1..=exhaustive candidates",
            ));
        }
        if self.exhaustive_candidates > MAX_TUNING_CANDIDATES {
            return Err(invalid(
                "tuning exhaustive candidates exceed the proposal cap",
            ));
        }
        if self.measured_pairs == 0 || self.measured_pairs > MAX_PAIRS {
            return Err(invalid("tuning measured pairs must be in 1..=64"));
        }
        if self.warmup_pairs > MAX_PAIRS || self.confirmation_pairs > MAX_PAIRS {
            return Err(invalid(
                "tuning warmup and confirmation pairs must be at most 64",
            ));
        }

        Ok(())
    }

    fn validate_budgets(&self) -> Result<(), TensorError> {
        if self.trial_ceiling.is_zero() || self.trial_ceiling > self.session_budget {
            return Err(invalid(
                "tuning trial ceiling must be in 1ns..=session budget",
            ));
        }
        if self.session_budget > self.owner_budget {
            return Err(invalid("tuning session budget exceeds the owner budget"));
        }
        if self.prepare_budget < self.trial_ceiling {
            return Err(invalid("tuning prepare budget is below the trial ceiling"));
        }
        if self.noise_margin_permille > MAX_PERMILLE
            || self.stale_margin_permille == 0
            || self.stale_margin_permille > MAX_PERMILLE
        {
            return Err(invalid("tuning margins must be at most 10000 permille"));
        }

        Ok(())
    }

    fn validate_retention(&self) -> Result<(), TensorError> {
        if self.record_entries < 4 || self.bucket_entries == 0 {
            return Err(invalid("tuning needs at least four records and one bucket"));
        }
        if self.record_bytes < u64::from(self.record_entries) {
            return Err(invalid("tuning record bytes are below one byte per record"));
        }
        if self.cooldown_calls == 0 || self.stale_period == 0 || self.stale_window == 0 {
            return Err(invalid(
                "tuning cooldown and stale settings must be nonzero",
            ));
        }

        Ok(())
    }
}

fn invalid(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Catalog, message)
}

/// One getter and one `with_` builder per field.
macro_rules! policy_fields {
    ($($documentation:literal $field:ident: $ty:ty, $setter:ident;)*) => {
        impl TuningPolicy {
            $(
                #[inline]
                #[doc = $documentation]
                pub const fn $field(&self) -> $ty {
                    self.$field
                }

                #[inline]
                #[must_use]
                #[doc = concat!("Replaces this setting: ", $documentation)]
                pub const fn $setter(mut self, value: $ty) -> Self {
                    self.$field = value;
                    self
                }
            )*
        }
    };
}

policy_fields! {
    "Whether trials are disabled, automatic or explicitly prepared."
    mode: TuningMode, with_mode;
    "Evidence collection level for eligible tuning sessions."
    rigor: Rigor, with_rigor;
    "Estimated recurrence count required before automatic tuning, in 1..=255."
    minimum_reuse: u32, with_minimum_reuse;
    "Issued-byte work threshold for automatic tuning admission."
    gate_issued_bytes: u64, with_gate_issued_bytes;
    "Arithmetic-work threshold for automatic tuning admission."
    gate_flops: u64, with_gate_flops;
    "Maximum candidates in the measured shortlist."
    candidates: u16, with_candidates;
    "Maximum enumerated candidates under exhaustive rigor."
    exhaustive_candidates: u16, with_exhaustive_candidates;
    "Warmup reference/candidate pairs per candidate."
    warmup_pairs: u16, with_warmup_pairs;
    "Measured reference/candidate pairs per candidate."
    measured_pairs: u16, with_measured_pairs;
    "Confirmation pairs used to recheck a provisional winner."
    confirmation_pairs: u16, with_confirmation_pairs;
    "Required winning margin in parts per thousand."
    noise_margin_permille: u16, with_noise_margin_permille;
    "Maximum baseline trial duration admitted for tuning."
    trial_ceiling: Duration, with_trial_ceiling;
    "Time budget for one automatic tuning session."
    session_budget: Duration, with_session_budget;
    "Cumulative tuning time budget for one runtime owner."
    owner_budget: Duration, with_owner_budget;
    "Time budget for one explicit preparation."
    prepare_budget: Duration, with_prepare_budget;
    "Optional narrow-only trial worker ceiling; zero clamps to one worker."
    trial_workers: Option<u32>, with_trial_workers;
    "Byte ceiling for checked private trial outputs and comparison working sets."
    scratch_bytes: u64, with_scratch_bytes;
    "Maximum retained tuning records."
    record_entries: u32, with_record_entries;
    "Maximum bytes retained by the tuning record table."
    record_bytes: u64, with_record_bytes;
    "Maximum retained shape-bucket winners."
    bucket_entries: u32, with_bucket_entries;
    "Base call cooldown before a subject can be retuned, increasing with staleness."
    cooldown_calls: u32, with_cooldown_calls;
    "Production-call sampling period for detecting stale measured choices."
    stale_period: u32, with_stale_period;
    "Consecutive slow samples required to mark a measured choice stale."
    stale_window: u16, with_stale_window;
    "Slowdown margin for stale detection, in parts per thousand."
    stale_margin_permille: u16, with_stale_margin_permille;
}

impl Default for TuningPolicy {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TuningMode {
    #[inline]
    /// Stable lowercase name used in tuning metadata.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Automatic => "automatic",
            Self::Explicit => "explicit",
        }
    }
}

impl Rigor {
    #[inline]
    /// Stable lowercase name used in tuning metadata.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Estimate => "estimate",
            Self::Measure => "measure",
            Self::Exhaustive => "exhaustive",
        }
    }
}

const fn assert_copy_hash<T: Copy + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync>() {}
const _: () = assert_copy_hash::<TuningMode>();
const _: () = assert_copy_hash::<Rigor>();
const _: () = assert_copy_hash::<TuningPolicy>();
