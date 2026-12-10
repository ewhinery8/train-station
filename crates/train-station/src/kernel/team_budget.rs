//! Issued-traffic team cap for bandwidth-bound bodies.
//!
//! 64 KiB of estimated issued traffic per worker is the initial candidate.
//! Autotuning may tune it. The cap stays inside the existing team maximum of 4.

/// Issued bytes that justify one additional worker on a bandwidth-bound body.
pub(crate) const ISSUED_BYTES_PER_WORKER: u64 = 64 * 1024;
const MAX_BANDWIDTH_TEAM: u32 = 4;

/// Largest team in {1, 2, 4} whose share of `issued_bytes` is at least 64 KiB.
#[inline]
pub(crate) fn bandwidth_workers(issued_bytes: u64, limit: u32) -> u32 {
    let limit = limit.clamp(1, MAX_BANDWIDTH_TEAM);
    if limit >= 4 && issued_bytes >= ISSUED_BYTES_PER_WORKER.saturating_mul(4) {
        4
    } else if limit >= 2 && issued_bytes >= ISSUED_BYTES_PER_WORKER.saturating_mul(2) {
        2
    } else {
        1
    }
}

/// Serial team plus every larger team the byte cap admits.
pub(crate) fn bandwidth_teams(issued_bytes: u64, limit: u32) -> impl Iterator<Item = u32> {
    let admitted = bandwidth_workers(issued_bytes, limit);
    [1, 2, 4]
        .into_iter()
        .filter(move |workers| *workers <= admitted)
}
