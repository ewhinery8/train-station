//! Candidate schedules for elementwise kernels.
use super::{
    CONFIG_VERSION, ConfigurationIdentity, ConfigurationMode, ConfigurationSet, IsaLane,
    KernelConfiguration, LiveSpan, PackingChoice, Proposal, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts,
};
use crate::kernel::matmul_blocking::PartitionMode;
use crate::kernel::team_budget::{bandwidth_teams, bandwidth_wide};

#[derive(Clone, Copy)]
pub(crate) struct ElementwiseSpec {
    pub isa: IsaLane,
    pub span: LiveSpan,
    pub numel: usize,
    pub worker_limit: u32,
    pub flops_per_element: u64,
    pub logical_bytes: u64,
    pub issued_bytes: u64,
    pub cache_bytes: u64,
    pub dtype_bytes: u16,
    /// Seed enumeration, or a page of the wider tuning shortlist.
    pub proposal: Proposal,
}

pub(crate) fn elementwise_candidates(spec: ElementwiseSpec) -> ConfigurationSet {
    let seed = seed_candidates(spec);

    #[cfg(any(test, feature = "validation"))]
    if crate::kernel::elementwise_gate::active() {
        return seed;
    }

    match spec.proposal.mode {
        ConfigurationMode::Seed => seed,
        ConfigurationMode::Propose { page } => super::proposals::elementwise(spec, seed).page(page),
    }
}

fn seed_candidates(spec: ElementwiseSpec) -> ConfigurationSet {
    let mut set = ConfigurationSet::EMPTY;
    if spec.numel == 0 {
        set.store(elementwise_config(1, spec, TailStrategy::ScalarCleanup));
        return set;
    }
    if spec.span == LiveSpan::General {
        set.store(strided_config(spec));
        return set;
    }

    // Equal-cost ties keep the first slot: a masked tail replaces up to `WIDTH - 1` scalar bodies.
    if spec.span == LiveSpan::Packed && matches!(spec.isa, IsaLane::Avx2 | IsaLane::Avx512) {
        set.store(elementwise_config(1, spec, TailStrategy::MaskedEdge));
    }
    set.store(elementwise_config(1, spec, TailStrategy::ScalarCleanup));

    // The narrow teams the issued traffic admits, then the team above four it admits.
    let teams = bandwidth_teams(spec.issued_bytes, spec.worker_limit)
        .chain(bandwidth_wide(spec.issued_bytes, spec.worker_limit));
    #[cfg(any(test, feature = "validation"))]
    let teams = crate::kernel::elementwise_gate::teams((spec.numel, spec.worker_limit), teams);

    for workers in teams {
        if workers == 1 {
            continue;
        }
        set.store(elementwise_config(
            workers,
            spec,
            TailStrategy::ScalarCleanup,
        ));
    }

    set
}

pub(super) fn elementwise_config(
    workers: u32,
    spec: ElementwiseSpec,
    tail: TailStrategy,
) -> KernelConfiguration {
    KernelConfiguration {
        identity: ConfigurationIdentity::new(
            super::names::span_name(spec.span, workers, tail),
            CONFIG_VERSION,
        ),
        resources: ResourceRequirements::new(workers),
        isa: spec.isa,
        tail,
        packing: PackingChoice::Direct,
        traversal: span_traversal(spec.span),
        replay: true,
        tile_m: 0,
        tile_n: spec.isa.lanes(usize::from(spec.dtype_bytes)) as u16,
        tile_k: 0,
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        force_only: false,
        work: elementwise_work(spec, spec.isa, workers),
    }
}

fn strided_config(spec: ElementwiseSpec) -> KernelConfiguration {
    KernelConfiguration {
        identity: ConfigurationIdentity::new("strided-direct-serial", CONFIG_VERSION),
        resources: ResourceRequirements::new(1),
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tile_m: 0,
        tile_n: 1,
        tile_k: 0,
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        force_only: false,
        work: elementwise_work(spec, IsaLane::Scalar, 1),
    }
}

pub(in crate::kernel::configuration) fn elementwise_work(
    spec: ElementwiseSpec,
    isa: IsaLane,
    workers: u32,
) -> WorkFacts {
    let flops = (spec.numel as u64).saturating_mul(spec.flops_per_element);
    let width = isa.lanes(usize::from(spec.dtype_bytes)) as u16;
    let useful = super::access::useful_lanes(width, spec.numel);
    let share = spec.cache_bytes / u64::from(workers.max(1));
    let cache = share.saturating_add(if workers > 1 { 64 } else { 0 });

    WorkFacts::analytical(
        (flops, spec.logical_bytes, spec.issued_bytes, cache),
        (spec.dtype_bytes.max(1), useful, width),
        false,
    )
}

const fn span_traversal(span: LiveSpan) -> Traversal {
    match span {
        LiveSpan::Packed => Traversal::PackedElementwise,
        LiveSpan::ScalarSplat => Traversal::ScalarSplat,
        LiveSpan::RowBroadcast => Traversal::RowBroadcast,
        LiveSpan::ContiguousInner => Traversal::ContiguousInner,
        LiveSpan::General => Traversal::StridedDirect,
    }
}
