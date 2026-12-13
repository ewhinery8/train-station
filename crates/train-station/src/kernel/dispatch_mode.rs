//! The runtime-wide policy for choosing among registered kernels.

use crate::kernel::{ConfigurationParameters, ForcedSchedule, KernelDescriptor};
use crate::runtime::ProviderIdentity;

/// How this runtime chooses among registered kernels.
// Stored once per runtime catalog; keep the copyable exact tuple inline.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum DispatchMode {
    /// Eligibility and analytical cost, with catalog priority as tie-break.
    Automatic,
    /// Require this identity for its operation; reject missing, ambiguous or ineligible matches.
    /// Explicit compilation retains ordinary source dispatch instead of whole-region variants,
    /// including registered generators. Required specialization fails with
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog). This policy is independent of automatic
    /// fusion.
    Force {
        /// Required kernel name.
        name: String,
        /// Required kernel semantic version.
        version: String,
        /// Required in-process provider, or any matching provider when absent.
        provider: Option<ProviderIdentity>,
        /// Required complete-schedule name, when specified.
        configuration: Option<String>,
        /// Required schedule identity version, when specified.
        configuration_version: Option<String>,
        /// Required schedule team size, when specified.
        workers: Option<u32>,
        /// Complete schedule identity for opt-in exact replay.
        parameters: Option<ConfigurationParameters>,
    },
}

impl DispatchMode {
    /// Selects eligible kernels by analytical cost and catalog priority.
    #[inline]
    pub const fn automatic() -> Self {
        Self::Automatic
    }

    /// Requires the named kernel and semantic version for its registered operation.
    pub fn force(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self::Force {
            name: name.into(),
            version: version.into(),
            provider: None,
            configuration: None,
            configuration_version: None,
            workers: None,
            parameters: None,
        }
    }

    /// Requires a kernel and named schedule; a zero worker request becomes one.
    #[inline]
    pub fn force_schedule(
        kernel: (impl Into<String>, impl Into<String>),
        schedule: (impl Into<String>, u32),
    ) -> Self {
        Self::Force {
            name: kernel.0.into(),
            version: kernel.1.into(),
            provider: None,
            configuration: Some(schedule.0.into()),
            configuration_version: None,
            workers: Some(if schedule.1 == 0 { 1 } else { schedule.1 }),
            parameters: None,
        }
    }

    /// Replays a provider-qualified complete schedule, including proposal-only blocking.
    ///
    /// Obtain `parameters` and `provider` from a registered kernel's
    /// [`SelectedPath`](crate::kernel::SelectedPath). Selection revalidates the tuple against the
    /// current signature, capabilities and bounded proposal list. An incompatible tuple or grant
    /// fails before the body runs; exact replay never substitutes a different schedule. This is an
    /// in-process policy, not a portable tuning-record format.
    pub fn force_exact(
        kernel: (impl Into<String>, impl Into<String>),
        provider: ProviderIdentity,
        parameters: ConfigurationParameters,
    ) -> Self {
        Self::Force {
            name: kernel.0.into(),
            version: kernel.1.into(),
            provider: Some(provider),
            configuration: Some(parameters.identity().name().into()),
            configuration_version: Some(parameters.identity().version().into()),
            workers: Some(parameters.workers()),
            parameters: Some(parameters),
        }
    }

    /// Qualifies a forced kernel or schedule by its in-process provider identity.
    ///
    /// Other operations keep automatic selection when the qualified kernel is
    /// registered only for a different operation. Automatic mode stays automatic.
    #[inline]
    pub fn require_provider(mut self, identity: ProviderIdentity) -> Self {
        if let Self::Force { provider, .. } = &mut self {
            *provider = Some(identity);
        }
        self
    }

    /// Requires the configuration identity version as well as its name.
    ///
    /// A version that is not the one the kernel enumerates is ineligible.
    #[inline]
    pub fn require_configuration_version(mut self, version: impl Into<String>) -> Self {
        if let Self::Force {
            configuration_version,
            ..
        } = &mut self
        {
            *configuration_version = Some(version.into());
        }
        self
    }

    /// A force request belongs only to its registered kernel, including its provider.
    #[inline]
    pub(crate) fn schedule_for(
        &self,
        kernel: &KernelDescriptor,
    ) -> (Option<ForcedSchedule<'_>>, Option<ConfigurationParameters>) {
        let Self::Force {
            name,
            version,
            provider,
            configuration,
            configuration_version,
            workers,
            parameters,
        } = self
        else {
            return (None, None);
        };

        if kernel.identity().name != name.as_str()
            || kernel.identity().version != version.as_str()
            || provider.is_some_and(|identity| kernel.provider() != identity)
        {
            return (None, None);
        }
        if parameters.is_some() {
            return (None, *parameters);
        }

        let forced = configuration
            .as_deref()
            .zip(*workers)
            .map(|(name, workers)| ForcedSchedule {
                name,
                workers,
                version: configuration_version.as_deref(),
            });
        (forced, None)
    }

    /// Whether dispatch is free to rank eligible registered kernels.
    #[inline]
    pub const fn is_automatic(&self) -> bool {
        matches!(self, Self::Automatic)
    }

    /// Required kernel name, absent in automatic mode.
    #[inline]
    pub fn forced_name(&self) -> Option<&str> {
        match self {
            Self::Automatic => None,
            Self::Force { name, .. } => Some(name.as_str()),
        }
    }

    /// Required kernel semantic version, absent in automatic mode.
    #[inline]
    pub fn forced_version(&self) -> Option<&str> {
        match self {
            Self::Automatic => None,
            Self::Force { version, .. } => Some(version.as_str()),
        }
    }

    /// Required in-process provider, if the force request is provider-qualified.
    #[inline]
    pub const fn forced_provider(&self) -> Option<ProviderIdentity> {
        match self {
            Self::Automatic => None,
            Self::Force { provider, .. } => *provider,
        }
    }

    /// Required schedule name, if the force request names a schedule.
    #[inline]
    pub fn forced_configuration(&self) -> Option<&str> {
        match self {
            Self::Automatic => None,
            Self::Force { configuration, .. } => configuration.as_deref(),
        }
    }

    /// Full tuple required by exact replay; ordinary short forcing has no tuple.
    #[inline]
    pub const fn forced_parameters(&self) -> Option<ConfigurationParameters> {
        match self {
            Self::Automatic => None,
            Self::Force { parameters, .. } => *parameters,
        }
    }

    /// Required schedule team size, if specified by the force request.
    #[inline]
    pub const fn forced_workers(&self) -> Option<u32> {
        match self {
            Self::Automatic => None,
            Self::Force { workers, .. } => *workers,
        }
    }
}
