//! Finite fusion schedules, live working sets and pre-execution cost comparison.
use crate::kernel::{
    ConfigurationMode, CostInput, ElementwiseSpec, KernelConfiguration, LiveSpan, MAX_PROPOSALS,
    Proposal, elementwise_candidates, estimate_cost,
};
use crate::plan::scratch::ScratchPlan;
use crate::plan::{Plan, tiled::TileNode};
use crate::runtime::WorkerClasses;

/// Facts a schedule is chosen for: output elements, external inputs, L1 size and the
/// per-rank gather buffers that compiled plans reserve for non-packed inputs.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScheduleFacts {
    pub(super) numel: usize,
    pub(super) external_inputs: usize,
    pub(super) l1_budget: u64,
    pub(super) gather_slots: usize,
    /// Largest team the schedule may use, at most the client's worker limit.
    pub(super) workers: u32,
    /// Worker classes and the issued bytes per extra worker for a runtime that may
    /// tune. The extra teams they admit join the list after the analytical choice.
    pub(super) ladder: Option<(WorkerClasses, u32)>,
}

/// Issued F32 words per output element: every node's operands plus its result, less the
/// round trip a paired node keeps in registers. Scales with `numel * 4` issued bytes.
pub(crate) fn issued_per_element(nodes: &[TileNode]) -> u64 {
    let pairs = nodes.iter().filter(|node| node.paired).count();
    let logical: usize = nodes.iter().map(|node| node.inputs.len() + 1).sum();
    (logical - 2 * pairs) as u64
}

/// Additional source read and staging write for each gathered stream. The tile bodies'
/// rereads are already included in `issued_per_element`, including repeated operands.
/// Aligned unit-stride tile windows can bypass this traffic at address binding.
#[inline]
pub(in crate::plan) fn staging_bytes(numel: usize, gathered: usize) -> u64 {
    (numel as u64)
        .saturating_mul(8)
        .saturating_mul(gathered as u64)
}

/// Smallest element count at which some node of the chain admits a team of `workers`
/// under `team_budget::bandwidth_workers`, evaluated per operation exactly as the
/// unfused operations do. A fused chain never parallelizes earlier than its parts.
pub(super) fn class_floor(nodes: &[TileNode], workers: u32) -> usize {
    let words = nodes
        .iter()
        .map(|node| node.inputs.len() as u64 + 1)
        .max()
        .unwrap_or(1);
    let bytes = crate::kernel::team_budget::ISSUED_BYTES_PER_WORKER * u64::from(workers);
    bytes.div_ceil(4 * words) as usize
}

pub(super) fn configure(
    plan: &mut Plan,
    nodes: &[TileNode],
    facts: ScheduleFacts,
) -> Option<(Box<[KernelConfiguration]>, usize)> {
    let ScheduleFacts {
        numel,
        external_inputs,
        l1_budget,
        gather_slots,
        workers,
        ladder,
    } = facts;

    let bytes = (numel as u64).saturating_mul(4);
    let pairs = nodes.iter().filter(|node| node.paired).count();
    let blocks = nodes.len() - pairs;
    let scratch_slots = blocks.saturating_sub(1).min(2);
    let logical = nodes
        .iter()
        .map(|node| bytes.saturating_mul((node.inputs.len() + 1) as u64))
        .fold(0u64, u64::saturating_add);
    let issued = logical.saturating_sub(bytes.saturating_mul((2 * pairs) as u64));
    let external = bytes.saturating_mul((external_inputs + 1) as u64);
    let resident = issued.saturating_sub(external);
    let source_cost = source_cost(nodes, numel, bytes);

    let spec = ElementwiseSpec {
        isa: plan.configuration.isa(),
        span: LiveSpan::Packed,
        numel,
        worker_limit: plan.worker_limit.min(workers),
        flops_per_element: nodes.len() as u64,
        logical_bytes: logical,
        issued_bytes: issued,
        cache_bytes: external,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };

    // Gather buffers are untouched while inputs are packed, so they never alter which
    // tiles fit or their cost; the bound resources still account every reserved frame.
    let tiles = |candidates: &[KernelConfiguration]| -> Vec<KernelConfiguration> {
        candidates
            .iter()
            .flat_map(|configuration| [1024u16, 512].map(|elements| (configuration, elements)))
            .filter(|(configuration, elements)| {
                let tile_bytes = u64::from(*elements) * 4;
                tile_bytes * scratch_slots as u64 * u64::from(configuration.workers()) <= bytes
                    && tile_bytes * (scratch_slots + 3) as u64 <= l1_budget / 2
            })
            .map(|(configuration, elements)| {
                configuration
                    .fusion_tile(elements, (nodes.len(), scratch_slots))
                    .reserve_tile_buffers(gather_slots)
            })
            .collect()
    };

    let seed = elementwise_candidates(spec).scalar_cleanup_only();
    let mut configurations = tiles(seed.as_slice());

    let cost = |configuration: &KernelConfiguration| {
        let calls = numel
            .div_ceil(configuration.tile_n().into())
            .saturating_mul(blocks)
            .saturating_add(nodes.len());
        estimate_cost(CostInput::from_work(
            configuration.workers(),
            configuration.work(),
            true,
        ))
        .interpreted((resident, configuration.workers()), calls)
    };

    let configuration = *configurations
        .iter()
        .min_by_key(|configuration| cost(configuration).ranking())?;

    if cost(&configuration).ranking() >= source_cost {
        return None;
    }

    let selected_cost = cost(&configuration);
    plan.configuration = configuration;
    plan.cost = selected_cost;

    if let Some(ladder) = ladder {
        let extras = ladder_candidates(spec, ladder);
        append_ladder(
            &mut configurations,
            tiles(&extras),
            scratch_slots + gather_slots,
        );
    }

    Some((configurations.into_boxed_slice(), scratch_slots))
}

/// Summed cost ranking of the unfused chain: each node at its own configuration's worker
/// count over `numel` elements and its operands' bytes.
#[inline]
fn source_cost(nodes: &[TileNode], numel: usize, bytes: u64) -> u64 {
    nodes
        .iter()
        .map(|node| {
            estimate_cost(CostInput::new(
                node.configuration.workers(),
                (
                    numel as u64,
                    bytes.saturating_mul((node.inputs.len() + 1) as u64),
                    true,
                ),
            ))
            .ranking()
        })
        .fold(0u64, u64::saturating_add)
}

/// Appends each tiled extra team that has a scratch frame of `frame_slots` and is not
/// already listed by its parameters.
#[inline]
fn append_ladder(
    configurations: &mut Vec<KernelConfiguration>,
    tiled_extras: Vec<KernelConfiguration>,
    frame_slots: usize,
) {
    for extra in tiled_extras {
        let frame = ScratchPlan::tiled(extra, frame_slots);
        let known = configurations
            .iter()
            .any(|existing| existing.parameters() == extra.parameters());

        if frame.is_some() && !known {
            configurations.push(extra);
        }
    }
}

/// The extra teams a runtime that may tune can try: every worker class the issued-byte
/// rule admits, up to the proposal bound. The analytical schedules are not repeated.
fn ladder_candidates(
    spec: ElementwiseSpec,
    (classes, team_bytes_kib): (WorkerClasses, u32),
) -> Vec<KernelConfiguration> {
    let pages = (MAX_PROPOSALS / crate::kernel::MAX_CANDIDATES) as u8;
    let mut extras = Vec::new();

    for page in 0..pages {
        let query = Proposal {
            mode: ConfigurationMode::Propose { page },
            classes,
            team_bytes_kib,
        };

        let set = elementwise_candidates(ElementwiseSpec {
            proposal: query,
            ..spec
        })
        .scalar_cleanup_only();
        extras.extend_from_slice(set.as_slice());

        if set.omitted() == 0 {
            break;
        }
    }

    extras
}

#[cfg(test)]
mod tests;
