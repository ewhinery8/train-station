//! Tuning shortlist: the same shared helpers, asked for more than the analytical seed.
//!
//! A [`ConfigurationQuery`](crate::kernel::ConfigurationQuery) in [`ConfigurationMode::Seed`] (the
//! default) enumerates exactly what dispatch has always ranked. In [`ConfigurationMode::Propose`]
//! the helpers return one page of a deterministic, deduplicated, legal list that always starts with
//! the seed schedules, so the analytical incumbent is on page zero. Teams come from the actual
//! worker classes instead of the fixed 1/2/4 ladder.
//!
//! List order: seed schedules, class teams in ascending size, tail variants, then
//! (matmul) blocking neighbours and packing flips. Each page holds at most
//! [`MAX_CANDIDATES`] schedules; [`ConfigurationSet::omitted`] counts the rest.

use super::{
    CACHE_LINE_F32, ConfigurationSet, IsaLane, KernelConfiguration, LiveSpan, MAX_CANDIDATES,
    TailStrategy, WorkerClasses,
};
use crate::kernel::{
    configuration::elementwise::{ElementwiseSpec, elementwise_config},
    configuration::reduction::ReductionShape,
};

/// Most schedules one proposal list holds: eight pages of eight.
pub const MAX_PROPOSALS: usize = 64;
/// Default issued bytes per extra elementwise worker, matching the analytical cap.
pub(super) const DEFAULT_TEAM_BYTES_KIB: u32 = 64;
/// Proposals admit a team at a quarter of the analytical per-worker byte cap, so a
/// trial can find a crossover the conservative cap misses. A stricter cap admits a
/// subset, so the loosest cap covers every cap in between.
const PROPOSAL_CAP_DIVISOR: u64 = 4;
const MINIMUM_TEAM_BYTES: u64 = 4096;

/// Which enumeration a [`ConfigurationQuery`](crate::kernel::ConfigurationQuery) asks for.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum ConfigurationMode {
    /// The analytical enumeration dispatch ranks on every call.
    #[default]
    Seed,
    /// One page of the wider tuning shortlist. Page zero starts with the [`Self::Seed`]
    /// schedules.
    Propose {
        /// Zero-based page of the bounded proposal list.
        page: u8,
    },
}

/// Enumeration mode and the facts only proposals read.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Proposal {
    pub(crate) mode: ConfigurationMode,
    pub(crate) classes: WorkerClasses,
    pub(crate) team_bytes_kib: u32,
}

impl Proposal {
    pub(crate) const SEED: Self = Self {
        mode: ConfigurationMode::Seed,
        classes: WorkerClasses::SEED,
        team_bytes_kib: DEFAULT_TEAM_BYTES_KIB,
    };

    /// Smallest issued bytes each extra elementwise or reduction worker must see.
    #[inline]
    pub(super) fn team_floor(self) -> u64 {
        (u64::from(self.team_bytes_kib) * 1024 / PROPOSAL_CAP_DIVISOR).max(MINIMUM_TEAM_BYTES)
    }

    /// Class team sizes of at least two workers that fit `limit`.
    pub(super) fn teams(self, limit: u32) -> impl Iterator<Item = u32> {
        self.classes
            .counts()
            .filter(move |&workers| workers >= 2 && workers <= limit)
    }
}

/// Deduplicated, bounded proposal list under construction.
pub(super) struct Proposals {
    items: Vec<KernelConfiguration>,
    overflow: usize,
}

impl Proposals {
    pub(super) fn seeded(seed: ConfigurationSet) -> Self {
        let mut list = Self {
            items: Vec::with_capacity(MAX_CANDIDATES * 2),
            overflow: 0,
        };

        for configuration in seed.as_slice() {
            list.push(*configuration);
        }

        list
    }

    /// Force-only schedules are never proposed: automatic binding would refuse them.
    pub(super) fn push(&mut self, configuration: KernelConfiguration) {
        if configuration.force_only {
            return;
        }

        let parameters = configuration.parameters();
        if self
            .items
            .iter()
            .any(|item| item.parameters() == parameters)
        {
            return;
        }

        if self.items.len() == MAX_PROPOSALS {
            self.overflow += 1;
        } else {
            self.items.push(configuration);
        }
    }

    pub(super) fn as_slice(&self) -> &[KernelConfiguration] {
        &self.items
    }

    /// Page `page` of the list. Later pages and anything past the cap are `omitted`.
    pub(super) fn page(&self, page: u8) -> ConfigurationSet {
        let start = usize::from(page) * MAX_CANDIDATES;
        let mut set = ConfigurationSet::EMPTY;

        for configuration in self.items.iter().skip(start).take(MAX_CANDIDATES) {
            set.store(*configuration);
        }

        let later = self.items.len().saturating_sub(start + MAX_CANDIDATES);
        set.with_omitted(later + self.overflow)
    }
}

/// Seed schedules, then every class team that pays, then masked-edge variants.
pub(super) fn elementwise(spec: ElementwiseSpec, seed: ConfigurationSet) -> Proposals {
    let mut list = Proposals::seeded(seed);
    if spec.numel == 0 || spec.span == LiveSpan::General {
        return list;
    }

    let floor = spec.proposal.team_floor();
    let pays = |workers: &u32| {
        spec.issued_bytes >= floor.saturating_mul(u64::from(*workers))
            && spec.numel >= *workers as usize * CACHE_LINE_F32
    };

    let teams: Vec<u32> = spec
        .proposal
        .teams(spec.worker_limit)
        .filter(pays)
        .collect();

    for &workers in &teams {
        list.push(elementwise_config(
            workers,
            spec,
            TailStrategy::ScalarCleanup,
        ));
    }

    if spec.span == LiveSpan::Packed && matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512) {
        for workers in std::iter::once(1).chain(teams) {
            list.push(elementwise_config(workers, spec, TailStrategy::MaskedEdge));
        }
    }

    list
}

/// Seed schedules, then power-of-two class teams. The canonical tree fixes the
/// reduction order, so only power-of-two teams are legal. Teams above four need one
/// independent destination per worker, because a single destination splits into at
/// most four canonical spans.
pub(super) fn reduction(
    shape: &ReductionShape,
    proposal: Proposal,
    seed: ConfigurationSet,
) -> Proposals {
    let mut list = Proposals::seeded(seed);
    let floor = proposal.team_floor();

    for workers in proposal.teams(shape.limit) {
        if !workers.is_power_of_two() || shape.issued < floor.saturating_mul(u64::from(workers)) {
            continue;
        }

        let exp = match workers {
            2 if shape.blocks >= 2 || shape.destinations >= 2 => Some(shape.pair_exp()),
            4 => shape.quad_exp(),
            2 => None,
            _ if shape.destinations >= workers as usize => Some(0),
            _ => None,
        };

        if let Some(exp) = exp {
            list.push(shape.config(workers, exp));
        }
    }

    list
}
