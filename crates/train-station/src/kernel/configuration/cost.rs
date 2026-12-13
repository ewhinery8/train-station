//! Analytical cost inputs and estimates: the rate-free structural model behind `estimate_cost`.

use super::{DISPATCH_UNITS, WorkFacts};

/// Analytical cost. The model has no peak or bandwidth rate input.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CostEstimate {
    pub(super) dispatch: u64,
    pub(super) pack: u64,
    pub(super) launch: u64,
    pub(super) flops: u64,
    pub(super) bytes: u64,
    pub(super) logical_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) peak_known: bool,
    pub(super) bandwidth_known: bool,
    pub(super) cache_known: bool,
    pub(super) ranking: u64,
}

/// Inputs for [`estimate_cost`](super::set::estimate_cost).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CostInput {
    pub(super) workers: u32,
    pub(super) flops: u64,
    pub(super) bytes: u64,
    pub(super) logical_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) bandwidth_bound: bool,
    pub(super) lane_waste: u64,
    pub(super) peak_known: bool,
    pub(super) bandwidth_known: bool,
    pub(super) cache_known: bool,
}

impl CostInput {
    #[inline]
    pub const fn new(workers: u32, traffic: (u64, u64, bool)) -> Self {
        Self {
            workers: if workers == 0 { 1 } else { workers },
            flops: traffic.0,
            bytes: traffic.1,
            logical_bytes: traffic.1,
            cache_bytes: traffic.1,
            bandwidth_bound: traffic.2,
            lane_waste: 0,
            peak_known: false,
            bandwidth_known: false,
            cache_known: false,
        }
    }

    #[inline]
    pub const fn from_work(workers: u32, work: WorkFacts, bandwidth_bound: bool) -> Self {
        Self {
            workers: if workers == 0 { 1 } else { workers },
            flops: work.flops,
            bytes: work.issued_bytes,
            logical_bytes: work.logical_bytes,
            cache_bytes: work.cache_bytes,
            bandwidth_bound,
            lane_waste: (work.lane_width.saturating_sub(work.useful_lanes)) as u64,
            peak_known: work.peak_known,
            bandwidth_known: work.bandwidth_known,
            cache_known: work.cache_known,
        }
    }
}

impl CostEstimate {
    #[cfg(test)]
    #[inline]
    pub const fn dispatch(self) -> u64 {
        self.dispatch
    }

    #[cfg(test)]
    #[inline]
    pub const fn pack(self) -> u64 {
        self.pack
    }

    #[cfg(test)]
    #[inline]
    pub const fn launch(self) -> u64 {
        self.launch
    }

    #[inline]
    pub const fn flops(self) -> u64 {
        self.flops
    }

    #[inline]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    #[inline]
    pub const fn logical_bytes(self) -> u64 {
        self.logical_bytes
    }

    #[inline]
    pub const fn cache_bytes(self) -> u64 {
        self.cache_bytes
    }

    #[inline]
    pub const fn peak_known(self) -> bool {
        self.peak_known
    }

    #[inline]
    pub const fn bandwidth_known(self) -> bool {
        self.bandwidth_known
    }

    #[inline]
    pub const fn cache_known(self) -> bool {
        self.cache_known
    }

    #[inline]
    pub const fn ranking(self) -> u64 {
        self.ranking
    }

    /// Seed hierarchy model only: a resident intermediate is charged per cache
    /// line, not as another external streaming buffer. Rates remain unknown.
    pub(crate) fn interpreted(mut self, (resident, workers): (u64, u32), calls: usize) -> Self {
        let share = u64::from(workers.clamp(1, 2));
        let dispatch = (calls as u64).saturating_mul(DISPATCH_UNITS);
        self.dispatch = self.dispatch.saturating_add(dispatch);
        self.ranking = self
            .ranking
            .saturating_sub(resident / share)
            .saturating_add(resident / (64 * share))
            .saturating_add(dispatch);

        self
    }
}
