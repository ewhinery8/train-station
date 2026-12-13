//! Memory-traffic, cache-size and worker-cap queries shared by the schedule generators.
use super::{
    CONFIG_VERSION, ConfigurationIdentity, ConfigurationMode, ConfigurationQuery, ConfigurationSet,
    IsaLane, KernelConfiguration, MAX_TEAM, PackingChoice, PartitionMode, ResourceRequirements,
    TailStrategy, Traversal, WorkFacts,
};
use crate::layout::Layout;

pub(crate) fn serial_direct(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let (flops, logical, issued, cache, dtype) = touched_traffic(query.signature());
    let width = isa.lanes(usize::from(dtype)) as u16;
    let useful = useful_lanes(width, flops as usize);
    let mut set = ConfigurationSet::EMPTY;
    set.store(KernelConfiguration {
        identity: ConfigurationIdentity::new(
            if isa == IsaLane::Scalar {
                "serial-scalar-cleanup"
            } else {
                "serial-vector-scalar-cleanup"
            },
            CONFIG_VERSION,
        ),
        resources: ResourceRequirements::new(1),
        isa,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: if isa == IsaLane::Scalar {
            Traversal::StridedDirect
        } else {
            Traversal::PackedElementwise
        },
        replay: true,
        tile_m: 0,
        tile_n: width,
        tile_k: 0,
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        force_only: false,
        work: WorkFacts::analytical(
            (flops, logical, issued, cache),
            (dtype, useful, width),
            false,
        ),
    });

    set
}

/// Cap enumerated teams at four workers, the client limit and detected physical cores.
///
/// A proposing query lifts the four-worker ceiling and the physical-core bound to the
/// largest worker class the client can be granted, never below the seed cap.
pub(crate) fn cap_workers(query: ConfigurationQuery<'_>) -> u32 {
    limit_workers(query, MAX_TEAM)
}

/// The client limit and detected physical cores, without the four-worker ceiling.
///
/// The limit of the kernel families whose teams grow past four with the work: they draw
/// those teams from [`wide_teams`](crate::kernel::team_budget::wide_teams). A proposing
/// query lifts the physical-core bound as [`cap_workers`] does.
pub(crate) fn team_limit(query: ConfigurationQuery<'_>) -> u32 {
    limit_workers(query, u32::MAX)
}

fn limit_workers(query: ConfigurationQuery<'_>, ceiling: u32) -> u32 {
    let seed = seed_cap_workers(query, ceiling);
    match query.mode() {
        ConfigurationMode::Seed => seed,
        ConfigurationMode::Propose { .. } => {
            seed.max(query.worker_limit().clamp(1, query.classes().largest()))
        }
    }
}

fn seed_cap_workers(query: ConfigurationQuery<'_>, ceiling: u32) -> u32 {
    let limit = query.worker_limit().clamp(1, ceiling);
    let Some(hardware) = query.hardware() else {
        return limit;
    };

    let cores = hardware
        .physical_core_count()
        .unwrap_or(hardware.logical_processor_count())
        .max(1);
    limit.min(cores)
}

/// Detected L2 capacity, when the snapshot recorded one.
pub(crate) fn detected_l2(query: ConfigurationQuery<'_>) -> Option<u64> {
    let hardware = query.hardware()?;
    hardware
        .cache_groups()
        .iter()
        .find(|group| group.level() == 2)
        .and_then(|group| group.size_bytes())
}

/// Detected L1 data cache capacity, when recorded.
pub(crate) fn detected_l1(query: ConfigurationQuery<'_>) -> Option<u64> {
    let hardware = query.hardware()?;
    hardware
        .cache_groups()
        .iter()
        .find(|group| group.level() == 1)
        .and_then(|group| group.size_bytes())
}

/// Detected last-level (highest level) cache capacity, when recorded.
pub(crate) fn detected_l3(query: ConfigurationQuery<'_>) -> Option<u64> {
    let hardware = query.hardware()?;
    hardware
        .cache_groups()
        .iter()
        .max_by_key(|group| group.level())
        .filter(|group| group.level() >= 3)
        .and_then(|group| group.size_bytes())
}

/// True when the profile cannot prove a single known core class for the team.
pub(crate) fn hybrid_or_unknown_cores(query: ConfigurationQuery<'_>) -> bool {
    let Some(hardware) = query.hardware() else {
        return true;
    };
    !hardware.core_classes_known() || hardware.hybrid_core_classes()
}

/// Address envelope from the first touched byte through the last, including holes.
///
/// This is not issued traffic and not a unique-element count.
pub(crate) fn span_bytes(layout: &Layout) -> u64 {
    match layout.address_span() {
        Some((start, end)) => end.saturating_sub(start) as u64,
        None => 0,
    }
}

/// Logical accesses, estimated unique footprint, and one-pass issued bytes.
pub(crate) fn layout_access(layout: &Layout, uses: u64) -> (u64, u64, u64) {
    let width = layout.element_stride().max(1) as u64;
    let logical = uses.saturating_mul(width);

    if uses == 0 {
        return (0, 0, 0);
    }

    let unique = issued_elements(layout);
    let issued = unique.saturating_mul(width);
    let span = span_bytes(layout);
    let cache = if repeats_axis(layout) || span < (layout.numel() as u64).saturating_mul(width) {
        span.max(width)
    } else {
        (layout.numel() as u64).saturating_mul(width)
    };

    (logical, cache, issued)
}

/// Distinct elements in the issued stream. A zero-stride axis contributes once.
fn issued_elements(layout: &Layout) -> u64 {
    if layout.numel() == 0 {
        return 0;
    }
    if layout.rank() == 0 {
        return 1;
    }

    let mut unique = 1u64;
    let mut varied = false;

    for (&dim, &stride) in layout.shape().iter().zip(layout.byte_strides()) {
        if dim > 1 && stride != 0 {
            unique = unique.saturating_mul(dim as u64);
            varied = true;
        }
    }

    if varied { unique } else { 1 }
}

fn repeats_axis(layout: &Layout) -> bool {
    layout
        .shape()
        .iter()
        .zip(layout.byte_strides())
        .any(|(&dim, &stride)| dim > 1 && stride == 0)
}

fn access_uses(layout: &Layout, consumer: u64) -> u64 {
    let numel = layout.numel() as u64;
    if numel == 0 {
        0
    } else if repeats_axis(layout) || numel < consumer {
        consumer.max(numel)
    } else {
        numel
    }
}

pub(crate) fn signature_access(signature: crate::kernel::KernelSignature<'_>) -> (u64, u64, u64) {
    let consumer = signature
        .outputs
        .first()
        .map(|spec| spec.layout.numel() as u64)
        .unwrap_or(0);

    let mut logical = 0u64;
    let mut cache = 0u64;
    let mut issued = 0u64;

    for input in signature.inputs {
        let (logical_i, cache_i, issued_i) =
            layout_access(input.layout, access_uses(input.layout, consumer));

        logical = logical.saturating_add(logical_i);
        cache = cache.saturating_add(cache_i);
        issued = issued.saturating_add(issued_i);
    }

    for output in signature.outputs {
        let uses = output.layout.numel() as u64;
        let (logical_i, cache_i, issued_i) = layout_access(output.layout, uses);

        logical = logical.saturating_add(logical_i);
        cache = cache.saturating_add(cache_i);
        issued = issued.saturating_add(issued_i);
    }

    (logical, cache, issued)
}

pub(super) fn team_counts_with(work: usize, limit: u32, grain: usize) -> impl Iterator<Item = u32> {
    let limit = limit.clamp(1, MAX_TEAM);
    let two = work >= grain.saturating_mul(2) && limit >= 2;
    let four = work >= grain.saturating_mul(8) && limit >= 4;

    [1, 2, 4].into_iter().filter(move |&workers| {
        workers <= limit && (workers == 1 || (workers == 2 && two) || (workers == 4 && four))
    })
}

/// Lanes a register of `width` lanes fills when `numel` elements remain.
pub(super) fn useful_lanes(width: u16, numel: usize) -> u16 {
    let width = usize::from(width);
    if numel == 0 || width <= 1 {
        1
    } else if numel >= width {
        width as u16
    } else {
        numel as u16
    }
}

pub(super) fn touched_traffic(
    signature: crate::kernel::KernelSignature<'_>,
) -> (u64, u64, u64, u64, u16) {
    let (logical, cache, issued) = signature_access(signature);
    let (flops, dtype) = match signature.outputs.first() {
        Some(output) => (
            output.layout.numel() as u64,
            output.layout.element_stride().max(1) as u16,
        ),
        None => (0, 1),
    };
    (flops, logical, issued, cache, dtype)
}

pub(super) fn reduction_traffic(query: ConfigurationQuery<'_>) -> (u64, u64, u64, u64, u16) {
    let signature = query.signature();
    let (_flops, logical, issued, cache, output_bytes) = touched_traffic(signature);
    // A reduction's element width is its input's; a probe without outputs has only that.
    let dtype = signature.inputs.first().map_or(output_bytes, |input| {
        input.layout.element_stride().max(1) as u16
    });
    let additions = signature
        .inputs
        .first()
        .map_or(0, |input| input.layout.numel() as u64);
    (additions, logical, issued, cache, dtype)
}
