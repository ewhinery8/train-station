//! Unpublished timing harness: fair scopes, raw samples, and a D7 probe.
//!
//! Performance stays report-only. This module is not the product crate API.

mod eligibility;
mod handoff_proof;
mod json_util;
pub mod memory;
mod memory_os;
mod memory_proof;
mod memory_report;
mod memory_snapshot;
mod memory_workload;
mod payload;
pub mod preflight;
mod probe;
pub mod promotions;
mod provenance;
mod scopes;
mod sha256;
pub(crate) mod statistics;
mod timing;
mod timing_status;
mod timing_traffic;
mod wheel_report;

use std::path::PathBuf;

use crate::ValidationError;
use crate::worker::TimingScope;

#[cfg(all(test, feature = "parallel"))]
pub(crate) use eligibility::configuration_key;
pub use eligibility::{Gate, judge};
pub(crate) use handoff_proof::apply as handoff_probe;
pub use scopes::parse_scopes;
pub use timing::literal_half_remainder::{HalfRemainderFacts, floor_remainder_half_facts};

/// Parsed `benchmark` arguments. Optional counts override the recorded profile.
pub struct BenchmarkRequest {
    pub validated_run: PathBuf,
    pub profile: String,
    pub scopes: Vec<TimingScope>,
    pub output: PathBuf,
    pub repeats: Option<u32>,
    pub blocks: Option<u32>,
    pub smoke: bool,
}

pub(super) struct Budget {
    repeats: u32,
    blocks: u32,
    warmup: u16,
    smoke: bool,
    min_block_ns: u64,
}

impl Budget {
    fn resolve(request: &BenchmarkRequest) -> Self {
        let smoke = request.smoke;
        Self {
            repeats: request.repeats.unwrap_or(if smoke { 1 } else { 5 }),
            blocks: request.blocks.unwrap_or(if smoke { 1 } else { 10 }),
            warmup: if smoke { 0 } else { 3 },
            smoke,
            min_block_ns: if smoke { 0 } else { 20_000_000 },
        }
    }

    #[inline]
    const fn repeats(&self) -> u32 {
        self.repeats
    }

    #[inline]
    const fn blocks(&self) -> u32 {
        self.blocks
    }

    #[inline]
    const fn warmup(&self) -> u16 {
        self.warmup
    }

    #[inline]
    const fn smoke(&self) -> bool {
        self.smoke
    }

    #[inline]
    const fn min_block_ns(&self) -> u64 {
        self.min_block_ns
    }
}

/// The frozen forward-warm literal `div_trunc` timing requests in schedule order, at `iterations`
/// timed calls after `warmup`, for process-level paired panels that need the scheduled rows.
#[must_use]
pub fn div_trunc_literal_requests(iterations: u32, warmup: u16) -> Vec<crate::worker::CaseRequest> {
    scopes::div_trunc_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// Finite plain F32/F64 rounded-division backward requests. The current detached candidate
/// refuses backward; these requests become matched work only after its derivative correction.
#[must_use]
pub fn div_trunc_backward_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::div_trunc_backward_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The frozen F64 literal `fmod` rows (forward warm then finite backward) in schedule order,
/// at `iterations` timed calls after `warmup`, for process-level paired panels.
#[must_use]
pub fn fmod_literal_requests(iterations: u32, warmup: u16) -> Vec<crate::worker::CaseRequest> {
    scopes::fmod_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The frozen F32 and F64 literal floor `remainder` rows (forward warm, then finite backward) in
/// schedule order, for the native-only clocks until the candidate has the operation.
#[must_use]
pub fn remainder_literal_requests(iterations: u32, warmup: u16) -> Vec<crate::worker::CaseRequest> {
    scopes::remainder_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The finite F16/BF16 floor `remainder` request census: every half and operand identity, layout,
/// count, worker budget and finite tracking mask. The candidate refuses the half-result rows and
/// produces the F32/F64-result rows, but no row is a candidate sample before its
/// baselines, so these are native-only requests, outside the default schedule.
#[must_use]
pub fn floor_remainder_half_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::floor_remainder_half::grid()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The frozen F32 and F64 literal `div_floor` rows (forward warm, then finite backward) in
/// schedule order, for the native-only clocks until the candidate has the operation.
#[must_use]
pub fn div_floor_literal_requests(iterations: u32, warmup: u16) -> Vec<crate::worker::CaseRequest> {
    scopes::div_floor_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The frozen forward-only integer literal `remainder` rows (I8, U8, I16, I32, I64) in schedule
/// order, for the native-only clocks until the candidate has the integer capability.
#[must_use]
pub fn remainder_integer_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::remainder_integer_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// Exact integer/mixed floor-division forward fixtures, outside the default schedule.
/// Native-only until the core integer capability; backward rows belong to their separate gate.
#[must_use]
pub fn div_floor_integer_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::div_floor_integer_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The 56 plain mixed floor-division rows, tracking only the floating operand.
#[must_use]
pub fn mixed_div_floor_backward_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::mixed_div_floor_backward_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The finite F16/BF16 `div_floor` request census: every half and operand identity, layout, count,
/// worker budget and finite tracking mask. The candidate refuses every row, so these are
/// native-only requests, outside the default schedule.
#[must_use]
pub fn div_floor_half_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::div_floor_half_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The frozen census facts of one half `div_floor` request, for process gates outside the crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HalfDivFloorFacts {
    result: &'static str,
    output_bytes: u64,
    seed_bytes: u64,
    gradient_bytes: u64,
    output_hash: Option<u64>,
}

impl HalfDivFloorFacts {
    /// The promoted result dtype name.
    #[inline]
    #[must_use]
    pub const fn result_dtype(self) -> &'static str {
        self.result
    }

    /// The promoted-dtype output bytes.
    #[inline]
    #[must_use]
    pub const fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    /// The promoted-dtype seed bytes (zero for a forward row).
    #[inline]
    #[must_use]
    pub const fn seed_bytes(self) -> u64 {
        self.seed_bytes
    }

    /// The requested gradient bytes, each at its operand's own width.
    #[inline]
    #[must_use]
    pub const fn gradient_bytes(self) -> u64 {
        self.gradient_bytes
    }

    /// Whether `output` has the census width and, for a half result, the oracle's hash.
    #[must_use]
    pub fn output_matches(self, output: &[u8]) -> bool {
        output.len() as u64 == self.output_bytes
            && self
                .output_hash
                .is_none_or(|hash| hash == timing::literal_half::fnv(output.iter().copied()))
    }
}

/// Whether exported output bytes equal the independent census of one half `div_floor` request:
/// the frozen output byte count and, for a half result, the oracle's output hash.
///
/// # Errors
/// Names the first census fact the request itself breaks.
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) fn half_div_floor_output_matches(
    request: &crate::worker::CaseRequest,
    output: &[u8],
) -> Result<bool, String> {
    use timing::literal_half::{Fault, census, fnv};
    let census = census(request, Fault::None, &mut std::collections::HashMap::new())?;
    Ok(output.len() as u64 == census.output_bytes
        && census
            .output_hash
            .is_none_or(|hash| hash == fnv(output.iter().copied())))
}

/// The frozen same-dtype literal `add`, `sub`, `mul` and true `div` rows (forward warm, then
/// finite backward) in schedule order, at `iterations` timed calls after `warmup`.
#[must_use]
pub fn arithmetic_literal_requests(
    iterations: u32,
    warmup: u16,
) -> Vec<crate::worker::CaseRequest> {
    scopes::arithmetic_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// The unchanged generated F32 `fmod` and `fmod_int` rows up to 65,537 elements, which
/// reproduce the incumbent clocks beside the literal rows.
#[must_use]
pub fn fmod_control_requests(iterations: u32, warmup: u16) -> Vec<crate::worker::CaseRequest> {
    scopes::fmod_control_items()
        .iter()
        .map(|item| timing::request(item, (iterations, warmup, 0)))
        .collect()
}

/// Runs the benchmark CLI: load a validated run, probe the host, time scopes, write JSONL.
pub fn run(request: BenchmarkRequest) -> Result<(), ValidationError> {
    let candidate = candidate_path();
    let reference = reference_path(&candidate);
    let source = eligibility::load(&request.validated_run, &request.profile, &candidate)?;
    let hardware = train_station::HardwareProfile::detect();
    let budget = Budget::resolve(&request);

    let mut items = scopes::schedule(&hardware, &request.scopes);

    let probe = probe::calibrate(&hardware);
    let owners = std::thread::available_parallelism()
        .map(|count| count.get() as u32)
        .unwrap_or(1);

    for item in &mut items {
        if item.fanout == u32::MAX {
            item.fanout = owners;
        }
    }

    let mut collected = timing::collect(TimingJob {
        candidate: &candidate,
        reference: reference.as_deref(),
        pairing: None,
        items: &items,
        budget: &budget,
        probe: &probe,
        source: &source,
        profile: &request.profile,
    });
    timing::fill_scaling(&mut collected.rows);

    wheel_report::publish(Publish {
        request: &request,
        source: &source,
        probe: &probe,
        hardware: &hardware,
        rows: &collected.rows,
        items: &items,
        failure: collected.failure.as_ref(),
        budget: &budget,
        candidate: &candidate,
    })?;

    if let Some(failure) = collected.failure {
        return Err(failure);
    }

    if collected.rows.iter().any(|row| row.status != "pass") {
        return Err(ValidationError::new(
            crate::ValidationErrorKind::Operation,
            "benchmark recorded failed or inconclusive blocks; see terminal report",
        ));
    }

    Ok(())
}

pub(super) struct TimingJob<'a> {
    candidate: &'a std::path::Path,
    reference: Option<&'a std::path::Path>,
    pairing: Option<&'a preflight::comparison::Pairing>,
    items: &'a [scopes::WorkItem],
    budget: &'a Budget,
    probe: &'a probe::ProbeReport,
    source: &'a eligibility::SourceRun,
    profile: &'a str,
}

pub(super) struct Publish<'a> {
    request: &'a BenchmarkRequest,
    source: &'a eligibility::SourceRun,
    probe: &'a probe::ProbeReport,
    hardware: &'a train_station::HardwareProfile,
    rows: &'a [timing::BlockRow],
    items: &'a [scopes::WorkItem],
    failure: Option<&'a ValidationError>,
    budget: &'a Budget,
    candidate: &'a std::path::Path,
}

fn candidate_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.join("train-station-candidate")))
        .unwrap_or_else(|| PathBuf::from("train-station-candidate"))
}

fn reference_path(candidate: &std::path::Path) -> Option<PathBuf> {
    let sibling = candidate
        .parent()
        .map(|dir| dir.join("train-station-reference"))
        .unwrap_or_else(|| PathBuf::from("train-station-reference"));
    sibling.is_file().then_some(sibling)
}

/// Frozen representative requests from the existing shipped-family schedule, one per
/// operation and forward/backward scope, serial and bounded to 65536 input elements.
/// Used by isolated before/after controls when shared dispatch changes.
pub fn regression_requests() -> Vec<crate::worker::CaseRequest> {
    let hardware = train_station::HardwareProfile::detect();
    let mut seen = std::collections::HashSet::new();
    scopes::schedule(
        &hardware,
        &[TimingScope::ForwardWarm, TimingScope::ForwardBackward],
    )
    .into_iter()
    .filter(|item| {
        item.workers == 1
            && item.fanout == 0
            // The named-literal `div_trunc` rows are new rows, not part of this frozen control set.
            && item.literal.is_none()
            && item
                .dims_a
                .iter()
                .map(|&value| u64::from(value))
                .product::<u64>()
                <= 65536
            && seen.insert((item.operation, item.scope.as_str()))
    })
    .map(|item| timing::request(&item, (128, 8, 0)))
    .collect()
}
