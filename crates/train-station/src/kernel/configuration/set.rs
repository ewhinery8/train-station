//! The bounded candidate set, its query, the cost estimate and the contiguous partition helpers.
use super::{
    CACHE_LINE_F32, CandidateAdmission, ConfigurationMode, ConfigurationParameters,
    ConfigurationQuery, ConfigurationSet, CostEstimate, CostInput, DISPATCH_UNITS, FallbackReason,
    KernelConfiguration, LAUNCH_UNITS, MAX_CANDIDATES, PACK_UNITS, Proposal, TailStrategy,
    WorkerClasses,
};
use crate::error::TensorError;
use crate::kernel::KernelSignature;
use crate::layout::Layout;
use crate::runtime::HardwareSnapshot;

impl ConfigurationSet {
    /// An empty bounded enumeration with no omitted schedules.
    pub const EMPTY: Self = Self {
        slots: [KernelConfiguration::OPAQUE; MAX_CANDIDATES],
        len: 0,
        omitted: 0,
    };

    /// Number of complete schedules stored in this set.
    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Whether the set stores no complete schedules.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Stored schedules in enumeration order.
    #[inline]
    pub fn as_slice(&self) -> &[KernelConfiguration] {
        &self.slots[..self.len as usize]
    }

    /// Finds a complete tuple without confusing equal short names or team sizes.
    pub(crate) fn matching(
        &self,
        parameters: ConfigurationParameters,
    ) -> Option<KernelConfiguration> {
        self.as_slice()
            .iter()
            .copied()
            .find(|configuration| configuration.parameters() == parameters)
    }

    /// Legal schedules this set could not hold. Zero for a complete enumeration.
    #[inline]
    pub const fn omitted(self) -> usize {
        self.omitted as usize
    }

    #[inline]
    pub(crate) fn with_omitted(mut self, omitted: usize) -> Self {
        self.omitted = omitted.min(usize::from(u16::MAX)) as u16;
        self
    }

    /// Stores a schedule, or counts it as omitted when the bounded set is full.
    pub fn push(&mut self, configuration: KernelConfiguration) -> CandidateAdmission {
        if (self.len as usize) >= MAX_CANDIDATES {
            self.omitted = self.omitted.saturating_add(1);
            return CandidateAdmission::Full;
        }

        self.slots[self.len as usize] = configuration;
        self.len += 1;
        CandidateAdmission::Admitted
    }

    pub(in crate::kernel::configuration) fn store(&mut self, configuration: KernelConfiguration) {
        let admitted = self.push(configuration);
        debug_assert_eq!(admitted, CandidateAdmission::Admitted);
    }

    /// Removes one stored schedule so a later [`Self::push`] can admit its replacement.
    ///
    /// Returns the removed schedule. `None` means that name was not stored.
    pub fn prune(&mut self, name: &str) -> Option<KernelConfiguration> {
        let len = self.len as usize;
        let mut found = None;
        let mut write = 0usize;

        for index in 0..len {
            if found.is_none() && self.slots[index].identity.name == name {
                found = Some(self.slots[index]);
                continue;
            }
            self.slots[write] = self.slots[index];
            write += 1;
        }

        self.len = write as u8;
        found
    }

    pub(crate) fn scalar_cleanup_only(mut self) -> Self {
        let mut kept = 0;
        for index in 0..self.len as usize {
            if self.slots[index].tail == TailStrategy::ScalarCleanup {
                self.slots[kept] = self.slots[index];
                kept += 1;
            }
        }

        self.len = kept as u8;
        self
    }
}

impl<'a> ConfigurationQuery<'a> {
    /// Queries analytical seed schedules, clamping the worker limit to at least one.
    #[inline]
    pub const fn new(
        signature: KernelSignature<'a>,
        hardware: Option<&'a HardwareSnapshot>,
        worker_limit: u32,
    ) -> Self {
        Self {
            signature,
            hardware,
            worker_limit: if worker_limit == 0 { 1 } else { worker_limit },
            proposal: Proposal::SEED,
        }
    }

    /// Asks for page `page` of the tuning shortlist and adopts the hardware's worker
    /// classes. Page zero starts with the analytical seed schedules.
    #[must_use]
    pub fn proposing(mut self, page: u8) -> Self {
        self.proposal.mode = ConfigurationMode::Propose { page };
        if let Some(hardware) = self.hardware {
            self.proposal.classes = hardware.worker_classes();
        }
        self
    }

    /// Replaces the worker classes proposals draw teams from.
    #[inline]
    #[must_use]
    pub const fn with_classes(mut self, classes: WorkerClasses) -> Self {
        self.proposal.classes = classes;
        self
    }

    /// Replaces the issued bytes per extra worker that bandwidth-bound proposals use.
    #[inline]
    #[must_use]
    pub const fn with_team_bytes_kib(mut self, kibibytes: u32) -> Self {
        self.proposal.team_bytes_kib = kibibytes;
        self
    }

    /// Whether this query requests analytical seeds or a proposal page.
    #[inline]
    pub const fn mode(self) -> ConfigurationMode {
        self.proposal.mode
    }

    /// Worker classes from which proposal team sizes are drawn.
    #[inline]
    pub const fn classes(self) -> WorkerClasses {
        self.proposal.classes
    }

    /// Issued kibibytes per extra worker used by bandwidth-bound proposals.
    #[inline]
    pub const fn team_bytes_kib(self) -> u32 {
        self.proposal.team_bytes_kib
    }

    #[inline]
    pub(crate) const fn proposal(self) -> Proposal {
        self.proposal
    }

    /// Metadata and numerical permissions the enumerated schedules must serve.
    #[inline]
    pub const fn signature(self) -> KernelSignature<'a> {
        self.signature
    }

    /// Hardware facts available for enumeration, when supplied by the caller.
    #[inline]
    pub const fn hardware(self) -> Option<&'a HardwareSnapshot> {
        self.hardware
    }

    /// Maximum team size permitted by this query.
    #[inline]
    pub const fn worker_limit(self) -> u32 {
        self.worker_limit
    }

    /// First output's layout, absent for an operation with no outputs.
    #[inline]
    pub fn output_layout(self) -> Option<&'a Layout> {
        self.signature.outputs.first().map(|spec| spec.layout)
    }
}

/// Structural prune. Unknown `P` and `B` are omitted, not replaced by a fake rate.
pub(crate) fn estimate_cost(input: CostInput) -> CostEstimate {
    let workers = u64::from(input.workers.max(1));

    let share = if input.bandwidth_bound {
        workers.min(2)
    } else {
        workers
    };

    let compute = if input.peak_known {
        0
    } else {
        input.flops.saturating_div(workers)
    };

    let traffic = if input.bandwidth_known {
        0
    } else {
        input.bytes.saturating_div(share.max(1))
    };

    let waste = input.lane_waste.saturating_mul(64);
    let dispatch = DISPATCH_UNITS;
    let pack = PACK_UNITS;
    let launch = LAUNCH_UNITS.saturating_mul(workers);

    CostEstimate {
        dispatch,
        pack,
        launch,
        flops: input.flops,
        bytes: input.bytes,
        logical_bytes: input.logical_bytes,
        cache_bytes: input.cache_bytes,
        peak_known: input.peak_known,
        bandwidth_known: input.bandwidth_known,
        cache_known: input.cache_known,
        ranking: dispatch
            .saturating_add(pack)
            .saturating_add(launch)
            .saturating_add(compute)
            .saturating_add(traffic)
            .saturating_add(waste),
    }
}

/// Contiguous disjoint partition. Interior starts snap to a cache line when the split allows.
pub(crate) fn partition_contiguous(numel: usize, rank: usize, workers: usize) -> (usize, usize) {
    if workers <= 1 {
        return if rank == 0 { (0, numel) } else { (0, 0) };
    }
    if rank >= workers {
        return (0, 0);
    }

    let start = split_boundary(numel, rank, workers);
    let end = split_boundary(numel, rank + 1, workers);
    if start >= end { (0, 0) } else { (start, end) }
}

fn split_boundary(numel: usize, index: usize, workers: usize) -> usize {
    if index == 0 {
        return 0;
    }
    if index >= workers {
        return numel;
    }

    let raw = index.saturating_mul(numel) / workers;
    let snapped = raw.next_multiple_of(CACHE_LINE_F32);
    if snapped > numel || (index + 1 < workers && snapped >= (index + 1) * numel / workers.max(1)) {
        raw
    } else {
        snapped
    }
}

/// Name, worker count, and optional configuration version for a forced schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ForcedSchedule<'a> {
    pub name: &'a str,
    pub workers: u32,
    pub version: Option<&'a str>,
}

/// Bind an already revalidated exact tuple without substituting a grant fallback.
pub(crate) fn bind_exact_configuration(
    configuration: KernelConfiguration,
    parameters: ConfigurationParameters,
    team: usize,
) -> Result<(KernelConfiguration, FallbackReason), TensorError> {
    if configuration.parameters() != parameters {
        return Err(TensorError::catalog("exact configuration binding mismatch"));
    }
    if !configuration.resources().fits_grant(team) {
        return Err(TensorError::catalog(
            "exact configuration does not fit the grant",
        ));
    }

    Ok((configuration, FallbackReason::Force))
}

/// Bind a whole eligible schedule to an admitted team. Never mutates only a worker field.
pub(crate) fn bind_configuration(
    preferred: KernelConfiguration,
    candidates: &[KernelConfiguration],
    grant: (usize, Option<ForcedSchedule<'_>>),
) -> Result<(KernelConfiguration, FallbackReason), TensorError> {
    let (team, forced) = grant;

    if let Some(forced) = forced {
        let found = candidates.iter().copied().find(|candidate| {
            candidate.identity.name == forced.name
                && candidate.workers() == forced.workers
                && forced
                    .version
                    .is_none_or(|required| candidate.identity.version == required)
        });
        let Some(found) = found else {
            return Err(TensorError::catalog("forced configuration is ineligible"));
        };

        if !found.resources.fits_grant(team) {
            return Err(TensorError::catalog(
                "forced configuration does not fit the grant",
            ));
        }

        return Ok((found, FallbackReason::Force));
    }

    let team = team.max(1);
    if !preferred.force_only && preferred.resources.fits_grant(team) {
        let reason = if preferred.workers() as usize == team {
            FallbackReason::Selected
        } else {
            FallbackReason::SmallerGrant
        };

        return Ok((preferred, reason));
    }

    let mut best: Option<KernelConfiguration> = None;
    for candidate in candidates {
        if candidate.force_only || !candidate.resources.fits_grant(team) {
            continue;
        }

        match best {
            None => best = Some(*candidate),
            Some(previous) if candidate.workers() > previous.workers() => best = Some(*candidate),
            _ => {}
        }
    }

    let Some(configuration) = best else {
        return Err(TensorError::catalog("no configuration fits the grant"));
    };

    Ok((configuration, FallbackReason::SmallerGrant))
}
