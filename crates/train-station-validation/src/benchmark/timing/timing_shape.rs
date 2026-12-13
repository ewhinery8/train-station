//! Roofline shaping for timed rows. Ceilings require matched probe evidence.

use super::super::probe::ProbeReport;
use crate::worker::WorkerOutcome;

/// Achieved/attainable above `1 + CALIBRATION_MARGIN` is a calibration failure,
/// not a speed result. The margin covers probe and clock noise on an unpinned host.
pub(crate) const CALIBRATION_MARGIN: f64 = 0.10;

/// Traffic basis for both intensity and memory level: issued (distinct-stream) bytes.
const DISPATCH_FLOOR_BYTES: u64 = 64 * 1024;

pub(crate) struct Observed {
    pub(crate) kernel_ns: u64,
    pub(crate) flops: u64,
    pub(crate) logical_bytes: u64,
    pub(crate) issued_bytes: u64,
    pub(crate) cache_bytes: u64,
    pub(crate) output_bytes: u64,
    pub(crate) write_only: bool,
    pub(crate) boolean: bool,
    pub(crate) iterations: u64,
    pub(crate) worker_budget: u32,
    pub(crate) uniform_workers: Option<u32>,
    pub(crate) admitted: u32,
    pub(crate) isa: u8,
    pub(crate) skipped: bool,
    pub(crate) reused: bool,
    pub(crate) fenced: bool,
    pub(crate) materialized: bool,
    pub(crate) debug_build: bool,
    pub(crate) failed: Option<String>,
}

pub(crate) struct Shaped {
    pub(crate) level: String,
    pub(crate) dram_bytes: u64,
    pub(crate) intensity: f64,
    pub(crate) attainable: f64,
    pub(crate) unit: String,
    pub(crate) fraction: f64,
    pub(crate) efficient: bool,
    pub(crate) bandwidth_known: bool,
    pub(crate) peak_known: bool,
    pub(crate) noise_hit: bool,
    /// Fraction above `1 + CALIBRATION_MARGIN`: the ceiling is wrong for this row.
    pub(crate) calibration_failed: bool,
    pub(crate) band_op: &'static str,
    pub(crate) band_working_set_bytes: Option<u64>,
}

pub(crate) fn shape_roofline(
    probe: &ProbeReport,
    observed: &Observed,
    clock: (u64, bool),
) -> Shaped {
    let (wall_ns, oracle) = clock;
    let noise_hit = crate::benchmark::probe::noise_inconclusive(probe.variability);
    let level = memory_level(probe, observed.issued_bytes);
    let dram_bytes = if level == "DRAM" {
        observed.issued_bytes
    } else {
        0
    };
    let band_op = band_op(observed);
    let seconds = (wall_ns as f64 / 1e9).max(1e-12);
    let calls = observed.iterations as f64;
    let intensity = observed.flops as f64 / observed.issued_bytes.max(1) as f64;
    let floor = level == "dispatch_floor";

    let mut shaped = Shaped {
        level,
        dram_bytes,
        intensity,
        attainable: 0.0,
        unit: String::new(),
        fraction: 0.0,
        efficient: false,
        bandwidth_known: false,
        peak_known: false,
        noise_hit,
        calibration_failed: false,
        band_op,
        band_working_set_bytes: None,
    };

    let (achieved, ready) = if floor {
        shaped.unit = "invocations_per_second".to_string();
        let serial = observed.uniform_workers == Some(1);
        if serial && probe.dispatch_floor_ns > 0.0 {
            shaped.attainable = 1e9 / probe.dispatch_floor_ns;
        }
        (calls / seconds, serial && probe.dispatch_floor_ns > 0.0)
    } else {
        let band = bandwidth_of(probe, observed, (&shaped.level, band_op));
        shaped.bandwidth_known = band.is_some();
        shaped.band_working_set_bytes = band.map(|band| band.working_set_bytes);
        let bandwidth = band.map_or(0.0, |band| band.bytes_per_second);

        if observed.flops == 0 {
            // Byte roofline in the schema's invocation unit: bandwidth / issued bytes per call.
            shaped.unit = "invocations_per_second".to_string();
            shaped.attainable = bandwidth / observed.issued_bytes.max(1) as f64;
            (calls / seconds, shaped.bandwidth_known)
        } else {
            shaped.unit = "flops_per_second".to_string();
            let peak = peak_of(probe, observed);
            shaped.peak_known = peak.is_some();
            let memory_ceiling = intensity * bandwidth;
            shaped.attainable = match (peak, shaped.bandwidth_known) {
                (Some(peak), true) => peak.min(memory_ceiling),
                (Some(peak), false) => peak,
                (None, true) => memory_ceiling,
                (None, false) => 0.0,
            };

            let achieved = observed.flops as f64 * calls / seconds;
            (achieved, shaped.peak_known && shaped.bandwidth_known)
        }
    };

    if noise_hit {
        shaped.attainable = 0.0;
        shaped.bandwidth_known = false;
        shaped.peak_known = false;
        return shaped;
    }

    if ready && shaped.attainable > 0.0 {
        shaped.fraction = achieved / shaped.attainable;
    }

    shaped.calibration_failed = shaped.fraction > 1.0 + CALIBRATION_MARGIN;
    shaped.efficient =
        ready && !floor && oracle && (0.8..=1.0 + CALIBRATION_MARGIN).contains(&shaped.fraction);

    shaped
}

fn memory_level(probe: &ProbeReport, issued_bytes: u64) -> String {
    if issued_bytes < DISPATCH_FLOOR_BYTES {
        return "dispatch_floor".to_string();
    }

    for cache in &probe.caches {
        if issued_bytes <= cache.bytes {
            return cache.level.to_string();
        }
    }
    // The DRAM probe uses a footprint at least twice the last cache. A timed
    // footprint only just above that cache can stay mostly cache-resident.

    if let Some(dram) = probe.bandwidth.iter().find(|band| band.level == "DRAM")
        && issued_bytes < dram.working_set_bytes
    {
        return "L3/DRAM transition".to_string();
    }

    "DRAM".to_string()
}

/// Read band when writes are at most 1/8 of issued traffic (reductions,
/// contractions with small outputs), else the read+write copy band.
fn band_op(observed: &Observed) -> &'static str {
    if observed.write_only {
        "write"
    } else if observed.boolean && observed.issued_bytes == observed.output_bytes.saturating_mul(3) {
        "triad"
    } else if observed.boolean && observed.issued_bytes == observed.output_bytes.saturating_mul(2) {
        "map"
    } else if observed.output_bytes.saturating_mul(8) <= observed.issued_bytes {
        "read"
    } else {
        "copy"
    }
}

/// Single-threaded probe bands only bound a serial team.
fn bandwidth_of<'a>(
    probe: &'a ProbeReport,
    observed: &Observed,
    key: (&str, &str),
) -> Option<&'a super::super::probe::Band> {
    if observed.uniform_workers != Some(1) {
        return None;
    }

    let (level, op) = key;
    let level = if level == "L3/DRAM transition" {
        probe.caches.last()?.level
    } else {
        level
    };

    probe
        .bandwidth
        .iter()
        .filter(|band| band.level == level && band.op == op)
        .filter(|band| band.bytes_per_second > 0.0)
        .min_by_key(|band| band.working_set_bytes.abs_diff(observed.issued_bytes))
}

pub(crate) fn peak_of(probe: &ProbeReport, observed: &Observed) -> Option<f64> {
    // Single-core probe peaks only match a serial team.
    if observed.uniform_workers != Some(1) {
        return None;
    }
    let name = match observed.isa {
        3 => "avx2",
        4 => "avx512",
        2 => "sse",
        1 => "scalar",
        _ => return None,
    };
    probe
        .peaks
        .iter()
        .find(|peak| peak.isa == name)
        .map(|peak| peak.flops_per_second)
}

pub(crate) fn assumption(
    row: (&Observed, &Shaped),
    flops_declared: bool,
    probe: &ProbeReport,
) -> String {
    let (observed, shaped) = row;

    let mut text = String::from(
        "SelectedPath logical, issued, and cache bytes are analytical estimates; intensity and memory level both use issued bytes",
    );

    if flops_declared {
        text.push_str(
            "; FLOPs are the validation-side per-element arithmetic declaration, not SelectedPath",
        );
    }

    if observed.write_only {
        text.push_str(
            "; fill reads no input: validation-side traffic is one output write and zero FLOPs",
        );
    }

    if observed.boolean {
        text.push_str("; Boolean bitwise operations are counted as zero floating-point operations; useful work is completed invocations and issued bytes");
    }

    text.push_str(&format!("; configured budget {}; maximum selected admission {}; uniform selected admission {:?}; active utilization is unobserved", observed.worker_budget, observed.admitted, observed.uniform_workers));
    text.push_str(&format!("; framework_overhead_ns is the lowest predeclared serial registry-path median ({}; five 20 ms blocks per path) copied onto every row, or controller minus invocation time for process_cold; kernel_time is the scoped block fence, not a numeric-kernel counter", probe.floor_path));

    if shaped.level == "dispatch_floor" && observed.uniform_workers != Some(1) {
        text.push_str(
            "; selected paths have multiple or unknown admissions; no matched dispatch-floor probe exists, so attainable ceiling is unknown",
        );
    }

    if shaped.level != "dispatch_floor" {
        text.push_str("; bandwidth ceiling is the single-thread ");
        text.push_str(shaped.band_op);
        text.push_str(" band");

        if let Some(working) = shaped.band_working_set_bytes {
            text.push_str(&format!(
                "; measured probe working set {working} bytes with one serial team"
            ));
            match shaped.band_op {
                "copy" => text.push_str("; copy divides the working set evenly between source and destination and counts both streams"),
                "map" => text.push_str("; independent XOR map divides the working set between one source and one destination and counts both streams; the measured probe command records its ISA"),
                "triad" => text.push_str("; independent XOR triad divides the working set between two sources and one destination and counts all three streams; the measured probe command records its ISA"),
                _ => {}
            }
        }

        if shaped.level == "L3/DRAM transition" {
            text.push_str(
                "; footprint is below the DRAM probe footprint and uses the measured last-cache band as an optimistic transition ceiling",
            );
        }

        if observed.flops == 0 {
            text.push_str(
                "; zero-FLOP row: attainable invocations/s is band bytes/s over issued bytes per call",
            );
        }
    }

    if shaped.noise_hit {
        text.push_str("; probe variability exceeded the noise rule so ceilings stay unlabeled");
    }

    if shaped.calibration_failed {
        text.push_str("; achieved exceeds the ceiling beyond the calibration margin");
    }

    if !shaped.bandwidth_known && !shaped.peak_known {
        text.push_str("; bandwidth_known and peak_known are false so DRAM traffic is not measured");
    } else {
        if !shaped.bandwidth_known {
            text.push_str("; bandwidth_known is false for the matched memory level or team");
        }
        if !shaped.peak_known {
            text.push_str("; peak_known is false for the matched ISA/team");
        }
    }

    if observed.output_bytes > 0 && observed.logical_bytes <= observed.output_bytes {
        text.push_str(
            "; logical bytes do not exceed output-numel bytes, so K-traffic is not claimed",
        );
    } else if observed.logical_bytes > observed.output_bytes {
        text.push_str("; logical bytes exceed output-numel bytes on the recorded path");
    }

    text.push_str(". Modeled DRAM equals issued bytes only when the footprint reaches the DRAM probe footprint. No hardware counters. Estimated DRAM traffic is never labeled measured.");
    text
}

pub(crate) fn observe(outcome: &WorkerOutcome) -> Observed {
    match outcome {
        WorkerOutcome::Timed { facts, paths, .. } => Observed {
            kernel_ns: facts.kernel_ns(),
            flops: facts.flops(),
            logical_bytes: facts.logical_bytes(),
            issued_bytes: facts.issued_bytes(),
            cache_bytes: facts.cache_bytes(),
            output_bytes: facts.output_bytes(),
            write_only: false,
            boolean: false,
            iterations: u64::from(facts.iterations().max(1)),
            worker_budget: facts.worker_budget(),
            uniform_workers: uniform_workers(paths),
            admitted: facts.admitted_workers(),
            isa: facts.isa(),
            skipped: facts.work_skipped(),
            reused: facts.reused_ready(),
            fenced: facts.fence_observed(),
            materialized: facts.materialized_inside(),
            debug_build: facts.debug_build() || cfg!(debug_assertions),
            failed: None,
        },
        WorkerOutcome::Failure { message, .. } => Observed {
            failed: Some(message.clone()),
            ..empty_observed()
        },
        WorkerOutcome::Outputs(_) | WorkerOutcome::Checked { .. } => Observed {
            failed: Some("worker returned an untimed outcome".to_string()),
            ..empty_observed()
        },
        WorkerOutcome::Completed { .. } => Observed {
            failed: Some("lifecycle proof is ineligible for timing".to_string()),
            ..empty_observed()
        },
    }
}

const fn empty_observed() -> Observed {
    Observed {
        kernel_ns: 0,
        flops: 0,
        logical_bytes: 0,
        issued_bytes: 0,
        cache_bytes: 0,
        output_bytes: 0,
        write_only: false,
        boolean: false,
        iterations: 1,
        worker_budget: 0,
        uniform_workers: None,
        admitted: 0,
        isa: 1,
        skipped: false,
        reused: false,
        fenced: true,
        materialized: false,
        debug_build: cfg!(debug_assertions),
        failed: None,
    }
}

fn uniform_workers(paths: &[crate::worker::PathId]) -> Option<u32> {
    let workers = paths.first()?.workers();
    (workers != 0 && paths.iter().all(|path| path.workers() == workers)).then_some(workers)
}
