//! Candidate schedules for reduction-tree kernels.
use super::{
    CANONICAL_CONFIG_VERSION, ConfigurationIdentity, ConfigurationMode, ConfigurationQuery,
    ConfigurationSet, IsaLane, KernelConfiguration, PackingChoice, PartitionMode,
    ResourceRequirements, TailStrategy, Traversal, WorkFacts, cap_workers,
};

pub(crate) fn reduction_tree(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let numel = query
        .signature()
        .inputs
        .first()
        .map(|input| input.layout.numel())
        .unwrap_or(0);
    reduction_tree_chunks(query, isa, numel)
}

/// Traffic stays on `query` (the whole source). `chunk_numel` is one destination.
pub(crate) fn reduction_tree_chunks(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    chunk_numel: usize,
) -> ConfigurationSet {
    enumerate(ReductionShape::of::<false>(query, isa, chunk_numel), query)
}

/// Mapped half leaves compute in F32 SIMD lanes rather than the scalar half adapter.
pub(crate) fn mapped_reduction_tree_chunks(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    chunk_numel: usize,
) -> ConfigurationSet {
    enumerate(ReductionShape::of::<true>(query, isa, chunk_numel), query)
}

fn enumerate(shape: ReductionShape, query: ConfigurationQuery<'_>) -> ConfigurationSet {
    let seed = seed_teams(&shape);
    match query.proposal().mode {
        ConfigurationMode::Seed => seed,
        ConfigurationMode::Propose { page } => {
            super::proposals::reduction(&shape, query.proposal(), seed).page(page)
        }
    }
}

impl ConfigurationSet {
    /// Extrema compare half storage in F32 lanes; their AVX-512 entry is scalar.
    pub(crate) fn for_extrema(mut self, query: ConfigurationQuery<'_>, isa: IsaLane) -> Self {
        let isa = if cfg!(target_arch = "x86_64") && isa != IsaLane::Avx512 {
            isa
        } else {
            IsaLane::Scalar
        };
        let numel = query
            .signature()
            .inputs
            .first()
            .map_or(0, |input| input.layout.numel());

        for configuration in &mut self.slots[..self.len as usize] {
            let width = isa.lanes(usize::from(configuration.work.dtype_bytes)) as u16;
            configuration.isa = isa;
            configuration.tile_n = width;
            configuration.work.lane_width = width;
            configuration.work.useful_lanes = super::access::useful_lanes(width, numel);
        }

        self
    }
}

/// Facts shared by the seed ladder and the tuning proposals of one reduction.
pub(super) struct ReductionShape {
    pub(super) blocks: usize,
    pub(super) destinations: usize,
    pub(super) limit: u32,
    pub(super) issued: u64,
    pub(super) schedule: ReductionSchedule,
}

impl ReductionShape {
    fn of<const VECTOR_HALF: bool>(
        query: ConfigurationQuery<'_>,
        isa: IsaLane,
        chunk_numel: usize,
    ) -> Self {
        let (flops, logical, issued, cache, dtype) = super::access::reduction_traffic(query);
        let half = query
            .signature()
            .inputs
            .first()
            .is_some_and(|input| crate::ops::shared::half_reduce::is_half(input.dtype));
        let dtype = if half { 4 } else { dtype };

        let isa = if half && !VECTOR_HALF {
            IsaLane::Scalar
        } else {
            isa
        };

        let numel = query
            .signature()
            .inputs
            .first()
            .map(|input| input.layout.numel())
            .unwrap_or(0);

        let blocks = if chunk_numel == 0 {
            0
        } else {
            // One canonical block is 4096 bytes whatever the element width.
            chunk_numel.div_ceil(4096 / usize::from(dtype).max(1))
        };

        Self {
            blocks,
            // Independent outputs can take a team even when each output is one block.
            // Span exponents stay on one output so a 2–3 output tree is not one span.
            destinations: numel.checked_div(chunk_numel).unwrap_or(0),
            limit: cap_workers(query),
            issued,
            schedule: ReductionSchedule {
                workers: 1,
                chunk_exp: 0,
                isa,
                traffic: (flops, logical, issued, cache, dtype),
                numel,
            },
        }
    }

    pub(super) fn config(&self, workers: u32, chunk_exp: u32) -> KernelConfiguration {
        reduction_config(ReductionSchedule {
            workers,
            chunk_exp,
            ..self.schedule
        })
    }

    /// Chunk exponent for a two-worker split of `blocks` canonical blocks.
    pub(super) fn pair_exp(&self) -> u32 {
        if self.blocks >= 2 {
            (self.blocks - 1).ilog2()
        } else {
            0
        }
    }

    /// Chunk exponent that covers `blocks` with four spans, when one exists.
    pub(super) fn quad_exp(&self) -> Option<u32> {
        team_four_exp(self.blocks, self.destinations)
    }
}

fn seed_teams(shape: &ReductionShape) -> ConfigurationSet {
    let byte_team = crate::kernel::team_budget::bandwidth_workers(shape.issued, shape.limit);
    let mut set = ConfigurationSet::EMPTY;
    set.store(shape.config(1, 0));
    if byte_team >= 2 && shape.limit >= 2 && (shape.blocks >= 2 || shape.destinations >= 2) {
        set.store(shape.config(2, shape.pair_exp()));
    }
    if byte_team >= 4
        && shape.limit >= 4
        && let Some(exp) = shape.quad_exp()
    {
        set.store(shape.config(4, exp));
    }

    set
}

fn team_four_exp(blocks: usize, destinations: usize) -> Option<u32> {
    if blocks >= 3 {
        let exp = (blocks - 1).ilog2();
        if exp >= 1 && reduction_spans_cover(blocks, exp - 1) {
            return Some(exp - 1);
        }
    }

    if destinations >= 4 { Some(0) } else { None }
}

fn reduction_spans_cover(blocks: usize, exp: u32) -> bool {
    let chunk = 1usize << exp;
    let mut pos = 0usize;
    let mut count = 0usize;

    while pos + chunk <= blocks && count < 4 {
        pos += chunk;
        count += 1;
    }

    if pos < blocks {
        if count >= 4 {
            return false;
        }
        pos = blocks;
    }

    pos == blocks
}

#[derive(Clone, Copy)]
pub(super) struct ReductionSchedule {
    pub(super) workers: u32,
    pub(super) chunk_exp: u32,
    pub(super) isa: IsaLane,
    pub(super) traffic: (u64, u64, u64, u64, u16),
    pub(super) numel: usize,
}

fn reduction_config(schedule: ReductionSchedule) -> KernelConfiguration {
    let ReductionSchedule {
        workers,
        chunk_exp,
        isa,
        traffic,
        numel,
    } = schedule;
    let (flops, logical, issued, cache, dtype) = traffic;
    let width = isa.lanes(usize::from(dtype)) as u16;
    let useful = super::access::useful_lanes(width, numel);

    KernelConfiguration {
        identity: ConfigurationIdentity::new(
            super::names::reduction_name(workers),
            CANONICAL_CONFIG_VERSION,
        ),
        resources: ResourceRequirements::new(workers),
        isa,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::ReductionSerial,
        replay: true,
        tile_m: 0,
        tile_n: width,
        tile_k: chunk_exp as u16,
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        force_only: false,
        work: WorkFacts::analytical(
            (flops, logical, issued, cache),
            (dtype, useful, width),
            false,
        ),
    }
}
