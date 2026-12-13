//! The schedules of one generated chain: which (block, vector width) pairs a fused entry
//! publishes to tuning, and which of them are legal for an extent.
//!
//! The first schedule is the analytical default. The others are a closed, hand-chosen
//! neighbourhood of it, not a grid: the search is bounded jointly by this list (at most
//! [`MAX_SCHEDULES`]), the entry's modules (one per distinct block, since tail elision
//! depends on the block) and the legality rule, which prunes a schedule that cannot beat the
//! default by construction. More occupancy is not assumed better: 128-thread blocks and
//! width 8 are present because they change blocks-per-SM and bytes-per-thread in
//! opposite directions, and the measurement decides.

/// Most schedules an entry publishes (core's candidate bound).
pub(crate) const MAX_SCHEDULES: usize = 8;

/// The neighbourhood tried after the default, in order of prior plausibility: a wider block
/// at the same width, a narrower block, wider threads, then narrower threads.
const NEIGHBOURS: [(u32, u32); MAX_SCHEDULES] = [
    (256, 4),
    (512, 4),
    (128, 4),
    (256, 8),
    (128, 8),
    (256, 2),
    (512, 2),
    (256, 1),
];

/// Static schedule names; the identity of a configuration must be `'static`.
pub(crate) const fn name(block: u32, width: u32) -> Option<&'static str> {
    Some(match (block, width) {
        (128, 1) => "cuda-b128-v1",
        (128, 2) => "cuda-b128-v2",
        (128, 4) => "cuda-b128-v4",
        (128, 8) => "cuda-b128-v8",
        (256, 1) => "cuda-b256-v1",
        (256, 2) => "cuda-b256-v2",
        (256, 4) => "cuda-b256-v4",
        (256, 8) => "cuda-b256-v8",
        (512, 1) => "cuda-b512-v1",
        (512, 2) => "cuda-b512-v2",
        (512, 4) => "cuda-b512-v4",
        (512, 8) => "cuda-b512-v8",
        (1024, 1) => "cuda-b1024-v1",
        (1024, 2) => "cuda-b1024-v2",
        (1024, 4) => "cuda-b1024-v4",
        (1024, 8) => "cuda-b1024-v8",
        _ => return None,
    })
}

/// The published `(block, width)` pairs: `default` first, then each neighbour that is not
/// the default, up to [`MAX_SCHEDULES`]. Only the default when `neighbours` is false.
pub(crate) fn schedules(default: (u32, u32), neighbours: bool) -> Vec<(u32, u32)> {
    let mut list = vec![default];
    if neighbours {
        for pair in NEIGHBOURS {
            if pair != default && list.len() < MAX_SCHEDULES {
                list.push(pair);
            }
        }
    }
    list
}

/// The modules `geometries` need: each distinct block in first-appearance order with the
/// widths its schedules use, scalar first (the scalar entry is in every module).
pub(crate) fn modules(geometries: &[(u32, u32)]) -> Vec<(u32, Vec<u32>)> {
    let mut blocks: Vec<u32> = Vec::new();
    for &(block, _) in geometries {
        if !blocks.contains(&block) {
            blocks.push(block);
        }
    }

    blocks
        .into_iter()
        .map(|block| (block, widths_of(geometries, block)))
        .collect()
}

/// The widths of `block`'s module: the scalar entry plus every width its schedules use,
/// ascending and distinct.
pub(crate) fn widths_of(geometries: &[(u32, u32)], block: u32) -> Vec<u32> {
    let mut widths = vec![1];
    widths.extend(
        geometries
            .iter()
            .filter(|(other, width)| *other == block && *width != 1)
            .map(|(_, width)| *width),
    );
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// Whether a tuning candidate (`ordinal > 0`) is worth a trial for `elements` on a device
/// with `sms` multiprocessors. Deterministic in its arguments, so a record never depends on
/// timing to exclude a schedule.
///
/// A candidate must give every thread block a full block's worth of vectors
/// (`elements >= block * width`), otherwise it launches one partial block and cannot differ
/// from the default except by padding; and width 8 needs at least one block per
/// multiprocessor, since fewer blocks leave multiprocessors idle while the default's
/// narrower threads would have fed them. The default itself is never pruned here.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
pub(crate) fn useful((block, width): (u32, u32), sms: u64, elements: u64) -> bool {
    let per_block = u64::from(block) * u64::from(width);
    elements >= per_block && (width < 8 || elements.div_ceil(per_block) >= sms)
}
