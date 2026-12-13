//! Host roofline calibration. Bandwidths are measured; op-row traffic stays an estimate.

use std::hint::black_box;
use std::time::Instant;

use train_station::runtime::{CpuExecutionOptions, HardwareProfile};
use train_station::{Runtime, Tensor};

use crate::worker::{CandidateCall, CandidateRegistry};

mod peak;
mod stream;

use stream::{per_cpu_rates, probe_work, stream_rate};

use peak::{scalar_peak, vector_peak};

pub(super) const NOISE_RULE: &str = "Independent repeats are kept when they fall outside the bootstrap interval of the median. Variability is (max-min)/median. A positive median with a finished repeat is usable. Variability above 1 marks the series inconclusive for a tight ceiling and does not delete samples or widen a tolerance.";

pub(super) struct ProbeReport {
    pub dispatch_floor_ns: f64,
    pub floor_path: &'static str,
    pub floor_paths: Vec<FloorPath>,
    /// Per-call medians of each timed dispatch-floor block.
    pub floor_samples: Vec<f64>,
    pub variability: f64,
    pub bandwidth: Vec<Band>,
    pub peaks: Vec<Peak>,
    pub caches: Vec<CacheSize>,
    pub repeats: u32,
}

pub(super) struct FloorPath {
    pub name: &'static str,
    pub samples: Vec<f64>,
    pub median_ns: f64,
}

pub(super) struct Band {
    pub level: &'static str,
    pub op: &'static str,
    pub bytes_per_second: f64,
    pub working_set_bytes: u64,
    pub command: String,
    pub samples: Vec<f64>,
    pub per_cpu: Vec<CpuBand>,
}

pub(super) struct CpuBand {
    pub cpu_id: u32,
    pub median_bytes_per_second: f64,
    pub samples: Vec<f64>,
}

pub(super) struct Peak {
    pub isa: &'static str,
    pub flops_per_second: f64,
}

pub(super) struct CacheSize {
    pub level: &'static str,
    pub bytes: u64,
}

pub(super) fn calibrate(hardware: &HardwareProfile) -> ProbeReport {
    let caches = cache_sizes(hardware);
    let repeats = 3u32;
    let mut bandwidth = Vec::new();

    for cache in &caches {
        // Large serial Boolean rows can occupy only 6-10 MiB of the last
        // cache. A half-cache copy probe (18 MiB here) undermeasures their
        // attainable rate, so retain measured probes at nearby footprints.
        if cache.level == "L3" {
            push_bands(
                &mut bandwidth,
                (cache.level, cache.bytes / 6, repeats),
                hardware.allowed_cpus(),
            );
            push_bands(
                &mut bandwidth,
                (cache.level, cache.bytes / 4, repeats),
                hardware.allowed_cpus(),
            );

            // The F32 copy crossover grid touches two streams of 1M four-byte
            // elements. Retain its exact footprint when it fits this cache.
            let copy_working = 8 * 1024 * 1024;
            if copy_working <= cache.bytes {
                push_band(
                    &mut bandwidth,
                    (cache.level, "copy", copy_working, repeats),
                    Some(hardware.allowed_cpus()),
                );
            }

            // The shipped large Boolean class uses llc/12 + 65,536 elements.
            // Match its two- and three-stream byte footprints exactly.
            let elements = cache.bytes / 12 + 65_536;
            push_band(
                &mut bandwidth,
                (cache.level, "map", elements * 2, repeats),
                Some(hardware.allowed_cpus()),
            );
            push_band(
                &mut bandwidth,
                (cache.level, "triad", elements * 3, repeats),
                Some(hardware.allowed_cpus()),
            );
        }

        let working = (cache.bytes / 2).max(8 * 1024);
        push_bands(
            &mut bandwidth,
            (cache.level, working, repeats),
            hardware.allowed_cpus(),
        );
    }

    let llc = caches
        .iter()
        .map(|cache| cache.bytes)
        .max()
        .unwrap_or(32 * 1024 * 1024);
    let dram = llc.saturating_mul(2).max(64 * 1024 * 1024);

    push_bands(
        &mut bandwidth,
        ("DRAM", dram, repeats),
        hardware.allowed_cpus(),
    );

    let mut peaks = vec![scalar_peak(repeats)];
    if let Some(peak) = vector_peak(repeats) {
        peaks.push(peak);
    }

    let floor_paths: Vec<FloorPath> = ["fill", "neg", "square"]
        .into_iter()
        .map(|name| {
            let samples = dispatch_floor_samples(name, FLOOR_BLOCKS);
            FloorPath {
                name,
                median_ns: median(&samples),
                samples,
            }
        })
        .collect();

    let selected = floor_paths
        .iter()
        .min_by(|left, right| left.median_ns.total_cmp(&right.median_ns))
        .expect("floor paths");
    let dispatch_floor_ns = selected.median_ns;
    let floor_path = selected.name;
    let floor_samples = selected.samples.clone();

    let mut variability = floor_paths
        .iter()
        .map(|path| series_variability(&path.samples))
        .fold(0.0_f64, f64::max);

    for band in &bandwidth {
        variability = variability.max(series_variability(&band.samples));
    }

    ProbeReport {
        dispatch_floor_ns,
        floor_path,
        floor_paths,
        floor_samples,
        variability,
        bandwidth,
        peaks,
        caches,
        repeats,
    }
}

fn push_bands(rows: &mut Vec<Band>, spec: (&'static str, u64, u32), allowed_cpus: &[u32]) {
    let (level, working, repeats) = spec;

    for op in ["read", "write", "copy", "map", "triad"] {
        // Freely scheduled copy workers need the existing attainable ceiling
        // across every allowed CPU, rather than whichever CPU runs this probe.
        let affinity = (op == "copy").then_some(allowed_cpus);
        push_band(rows, (level, op, working, repeats), affinity);
    }
}

fn push_band(
    rows: &mut Vec<Band>,
    spec: (&'static str, &'static str, u64, u32),
    allowed_cpus: Option<&[u32]>,
) {
    let (level, op, working, repeats) = spec;

    let stream_count = match op {
        "copy" | "map" => 2,
        "triad" => 3,
        _ => 1,
    };
    let working = (working / stream_count) * stream_count;

    let per_cpu = allowed_cpus
        .and_then(|cpus| per_cpu_rates((op, working, repeats), cpus))
        .unwrap_or_default();
    let selected = per_cpu.iter().max_by(|left, right| {
        left.median_bytes_per_second
            .total_cmp(&right.median_bytes_per_second)
    });

    let samples: Vec<_> = if allowed_cpus.is_some() {
        selected.map_or_else(Vec::new, |cpu| cpu.samples.clone())
    } else {
        (0..repeats).map(|_| stream_rate(op, working)).collect()
    };

    let scope = if let Some(cpu) = selected {
        format!("pinned_allowed_cpu_sweep selected_cpu={} ", cpu.cpu_id)
    } else if allowed_cpus.is_some() {
        "pinned_allowed_cpu_sweep_unavailable ".to_string()
    } else {
        String::new()
    };

    rows.push(Band {
        level,
        op,
        bytes_per_second: median(&samples),
        working_set_bytes: working,
        command: format!(
            "probe_{op} {scope}working_set={working} streams={stream_count} alignment=64 work={}",
            probe_work(op)
        ),
        samples,
        per_cpu,
    });
}

const FLOOR_BLOCKS: usize = 5;
const FLOOR_BLOCK_NS: u128 = 20_000_000;

/// Per-call dispatch floor candidate: a 1-element fill through the same
/// registry path and the timed rows' eval plus address-span fence. Each sample
/// is one clocked block of calls sized to at least 20 ms, divided by its calls.
fn dispatch_floor_samples(name: &'static str, blocks: usize) -> Vec<f64> {
    let registry = CandidateRegistry::seed().expect("seed registry");

    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(train_station::BuiltinCpuProvider)
        .expect("provider")
        .build()
        .expect("runtime");

    runtime.enter(|| {
        let inputs = [Tensor::from_iter([1.0f32], &[1]).expect("input")];
        let attributes = 0.5f32.to_le_bytes();
        let call = || {
            let outputs = registry
                .invoke(CandidateCall {
                    name,
                    version: "1.0.0",
                    attributes: if name == "fill" { &attributes } else { &[] },
                    inputs: &inputs,
                })
                .expect("dispatch");
            let output = outputs.first().expect("output");
            output.eval().expect("eval");
            black_box(output.layout().address_span())
        };

        let mut calls = 1_000u64;
        let started = Instant::now();

        for _ in 0..calls {
            black_box(call());
        }

        let fitted = started.elapsed().as_nanos().max(1);
        calls = ((FLOOR_BLOCK_NS * u128::from(calls)).div_ceil(fitted) as u64).max(calls);

        (0..blocks)
            .map(|_| {
                let started = Instant::now();

                for _ in 0..calls {
                    black_box(call());
                }

                started.elapsed().as_nanos() as f64 / calls as f64
            })
            .collect()
    })
}

fn cache_sizes(hardware: &HardwareProfile) -> Vec<CacheSize> {
    let mut sizes = Vec::new();

    for level in [1u8, 2, 3] {
        let bytes = hardware
            .cache_groups()
            .iter()
            .filter(|group| group.level() == level)
            .filter_map(|group| group.size_bytes())
            .max();
        if let Some(bytes) = bytes {
            let name = match level {
                1 => "L1",
                2 => "L2",
                _ => "L3",
            };
            sizes.push(CacheSize { level: name, bytes });
        }
    }

    sizes
}

pub(super) fn median(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }

    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mid = ordered.len() / 2;

    if ordered.len().is_multiple_of(2) {
        (ordered[mid - 1] + ordered[mid]) / 2.0
    } else {
        ordered[mid]
    }
}

pub(super) fn series_variability(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }

    let mid = median(samples);
    if mid <= 0.0 {
        return 0.0;
    }

    let min = samples.iter().copied().fold(f64::MAX, f64::min);
    let max = samples.iter().copied().fold(0.0, f64::max);

    (max - min) / mid
}

/// True when the probe series is too noisy for a tight ceiling label.
#[inline]
pub(super) const fn noise_inconclusive(variability: f64) -> bool {
    variability > 1.0
}

#[cfg(test)]
mod tests;
