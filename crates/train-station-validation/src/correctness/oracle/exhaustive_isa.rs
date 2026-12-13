//! Scalar, SSE2, and AVX2 bodies for the unary exhaustive domain.

use std::thread;
use std::time::Instant;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuFeatures;
use train_station::{BuiltinCpuProvider, GeluApproximation, Runtime};

use super::exhaustive::{ChunkScore, DOMAIN};
use super::exhaustive_fused::{self, FusedLane};
use super::exhaustive_unary::{
    CLAMP_MAX, CLAMP_MIN, CandidateRun, LEAKY_RELU_SLOPE, run_candidate, score_outputs,
};
use super::types::ExhaustiveReport;
use crate::ValidationError;
use crate::correctness::seed_families::outside_domain;

const CHUNK: u32 = 1 << 20;
const EXAMPLE_CAP: usize = 16;

/// Forced elementwise body. `sse2` is the registered `*_cpu_sse` kernel.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum ForcedIsa {
    Scalar,
    Sse2,
    Avx2,
}

impl ForcedIsa {
    pub(super) const ALL: [Self; 3] = [Self::Scalar, Self::Sse2, Self::Avx2];

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "sse2",
            Self::Avx2 => "avx2",
        }
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "sse",
            Self::Avx2 => "avx2",
        }
    }
}

pub(super) fn kernel_name(family: &str, isa: ForcedIsa) -> String {
    format!("{family}_cpu_{}", isa.suffix())
}

/// Full domain on scalar, SSE2, and AVX2, including eligible fused attribute tiles.
pub(in crate::correctness) fn exhaustive_forced(
    family: &'static str,
    workers: usize,
) -> Result<Vec<ExhaustiveReport>, ValidationError> {
    require_host()?;
    let workers = workers.max(1);
    let mut parts = Vec::with_capacity(workers);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            handles.push(
                scope.spawn(move || worker_lane(family, worker as u64, workers as u64, DOMAIN)),
            );
        }
        for handle in handles {
            parts.push(handle.join().expect("exhaustive worker"));
        }
    });

    let count = if exhaustive_fused::supports(family) {
        6
    } else {
        3
    };
    let mut tally: Vec<_> = (0..count).map(|_| LaneLocal::new()).collect();

    for part in parts {
        let local = part.map_err(ValidationError::setup)?;
        for (lane, piece) in tally.iter_mut().zip(local) {
            lane.merge(piece);
        }
    }

    let inplace = inplace_shard(family)?;
    Ok(finish_reports(family, &tally, inplace))
}

fn finish_reports(
    family: &'static str,
    tally: &[LaneLocal],
    inplace: [u64; 3],
) -> Vec<ExhaustiveReport> {
    let mut reports: Vec<_> = tally
        .iter()
        .enumerate()
        .map(|(index, lane)| {
            let mut report = lane.report(family, ForcedIsa::ALL[index % 3]);
            if index >= 3 {
                report.kernel = "interpreted_tile".to_string();
                report.isa.push_str("_fused");
                report.complete = false;
            }
            report
        })
        .collect();

    for (report, mismatches) in reports.iter_mut().zip(inplace) {
        report.inplace_mismatch_count = mismatches;
        report.complete = report.complete
            && report.bitwise_mismatch_count == 0
            && report.inplace_mismatch_count == 0;
    }

    let avx = reports[2].clone();

    // Oracle scores transfer only through a complete bitwise-equal direct domain.
    if reports[..3]
        .iter()
        .all(|report| report.tested_count == DOMAIN && report.bitwise_mismatch_count == 0)
    {
        for (index, report) in reports.iter_mut().enumerate() {
            if index == 2 || report.bitwise_mismatch_count != 0 {
                continue;
            }
            report.max_ulp = avx.max_ulp;
            report.unresolved_oracle = avx.unresolved_oracle;
            report.class_failures = avx.class_failures;
            report.outside_domain = avx.outside_domain;
            report.ulp_histogram = avx.ulp_histogram;
            report.unresolved_inputs = avx.unresolved_inputs.clone();
            report.complete = report.tested_count == DOMAIN
                && avx.tested_count == DOMAIN
                && avx.unresolved_oracle == 0
                && avx.class_failures == 0
                && report.bitwise_mismatch_count == 0
                && report.inplace_mismatch_count == 0;
        }
    }

    reports
}

fn worker_lane(
    family: &str,
    worker: u64,
    workers: u64,
    domain: u64,
) -> Result<Vec<LaneLocal>, String> {
    let runtimes = [
        forced_runtime(family, ForcedIsa::Scalar)?,
        forced_runtime(family, ForcedIsa::Sse2)?,
        forced_runtime(family, ForcedIsa::Avx2)?,
    ];
    let names = [
        kernel_name(family, ForcedIsa::Scalar),
        kernel_name(family, ForcedIsa::Sse2),
        kernel_name(family, ForcedIsa::Avx2),
    ];
    let mut checked = [false; 3];

    let fused: Vec<_> = if exhaustive_fused::supports(family) {
        ForcedIsa::ALL
            .into_iter()
            .map(|isa| FusedLane::new(family, isa, domain.min(u64::from(CHUNK)) as usize))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let mut tally: Vec<_> = (0..3 + fused.len()).map(|_| LaneLocal::new()).collect();
    let mut inputs = Vec::with_capacity(CHUNK as usize);
    let mut start = worker * u64::from(CHUNK);

    while start < domain {
        let end = (start + u64::from(CHUNK)).min(domain);
        inputs.clear();
        inputs.extend((start..end).map(|bits| f32::from_bits(bits as u32)));
        let outside = inputs
            .iter()
            .filter(|value| outside_domain(family, **value))
            .count() as u64;

        let mut outputs = Vec::with_capacity(3);
        for index in 0..3 {
            let began = Instant::now();
            let produced = runtimes[index]
                .enter(|| run_candidate(family, &inputs))?
                .map_err(|(kind, message)| format!("{family} run raised {kind:?}: {message}"))?;
            tally[index].wall_ns += u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            confirm(&runtimes[index], &names[index], &mut checked[index])?;
            outputs.push(produced);
        }

        for (index, lane) in fused.iter().enumerate() {
            let began = Instant::now();
            let produced = lane.run(&inputs)?;
            let score = &mut tally[index + 3];
            score.wall_ns += u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            note_bits(&inputs, &produced, &outputs[index], score);
            score.tested += end - start;
            score.shards += 1;
        }

        let [scalar_out, sse_out, avx_out] = outputs
            .try_into()
            .map_err(|_| format!("{family} missing an ISA output"))?;
        note_bits(&inputs, &scalar_out, &avx_out, &mut tally[0]);
        note_bits(&inputs, &sse_out, &avx_out, &mut tally[1]);
        let mut score = ChunkScore {
            outside_domain: outside,
            ..ChunkScore::default()
        };
        score_outputs(family, &inputs, &avx_out, &mut score)?;
        tally[2].add(end - start, &score);

        for lane in tally.iter_mut().take(2) {
            lane.tested += end - start;
            lane.shards += 1;
        }

        start += workers * u64::from(CHUNK);
    }

    for (index, name) in names.iter().enumerate() {
        if !checked[index] {
            return Err(format!("{name} dispatched no kernel"));
        }
    }

    Ok(tally)
}

#[cfg(test)]
mod tests;

fn note_bits(inputs: &[f32], got: &[f32], avx: &[f32], tally: &mut LaneLocal) {
    for ((left, right), input) in got.iter().zip(avx).zip(inputs) {
        if left.to_bits() != right.to_bits() {
            tally.bitwise += 1;
            if tally.examples.len() < EXAMPLE_CAP {
                tally.examples.push(input.to_bits());
            }
        }
    }
}

fn confirm_named(runtime: &Runtime, name: &str) -> Result<(), ValidationError> {
    let paths = runtime.selected_paths();
    let Some(path) = paths.first() else {
        return Err(ValidationError::setup(format!(
            "{name} dispatched no kernel"
        )));
    };

    if path.name != name {
        return Err(ValidationError::setup(format!(
            "forced {name} but ran {}",
            path.name
        )));
    }

    Ok(())
}

fn confirm(runtime: &Runtime, name: &str, checked: &mut bool) -> Result<(), String> {
    if *checked {
        return Ok(());
    }
    let paths = runtime.selected_paths();
    let Some(path) = paths.first() else {
        return Ok(());
    };
    if path.name != name {
        return Err(format!("forced {name} but ran {}", path.name));
    }

    *checked = true;
    Ok(())
}

fn forced_runtime(family: &str, isa: ForcedIsa) -> Result<Runtime, String> {
    let name = kernel_name(family, isa);
    let builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .map_err(|error| error.to_string())?;
    builder
        .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
        .dispatch_trace_limit(1)
        .build()
        .map_err(|error| error.to_string())
}

fn require_host() -> Result<(), ValidationError> {
    let host = CpuFeatures::detect();

    if !host.sse2() {
        return Err(ValidationError::setup("hardware-deferred sse2"));
    }
    if !host.avx2() || !host.fma() {
        return Err(ValidationError::setup("hardware-deferred avx2"));
    }

    Ok(())
}

/// `foo_` versus out-of-place on the valid inputs of the first chunk.
fn inplace_shard(family: &str) -> Result<[u64; 3], ValidationError> {
    let inputs: Vec<f32> = (0..u64::from(CHUNK))
        .map(|bits| f32::from_bits(bits as u32))
        .collect();

    let mut mismatches = [0u64; 3];
    for (index, isa) in ForcedIsa::ALL.iter().enumerate() {
        let name = kernel_name(family, *isa);
        let runtime = forced_runtime(family, *isa).map_err(ValidationError::setup)?;
        let out_of_place = runtime
            .enter(|| run_candidate(family, &inputs))
            .map_err(ValidationError::setup)?
            .map_err(|(kind, message)| ValidationError::setup(format!("{kind:?} {message}")))?;
        confirm_named(&runtime, &name)?;

        runtime.clear_selected_paths();
        let in_place = runtime
            .enter(|| run_inplace(family, &inputs))
            .map_err(ValidationError::setup)?
            .map_err(|(kind, message)| ValidationError::setup(format!("{kind:?} {message}")))?;
        confirm_named(&runtime, &name)?;

        mismatches[index] = out_of_place
            .iter()
            .zip(&in_place)
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count() as u64;
    }

    Ok(mismatches)
}

pub(super) fn run_inplace(family: &str, inputs: &[f32]) -> Result<CandidateRun, String> {
    let mut tensor = train_station::Tensor::from_iter(inputs.iter().copied(), &[inputs.len()])
        .map_err(|error| error.to_string())?;
    let result = match family {
        "exp" => tensor.exp_(),
        "exp2" => tensor.exp2_(),
        "expm1" => tensor.expm1_(),
        "log" => tensor.log_(),
        "log2" => tensor.log2_(),
        "log10" => tensor.log10_(),
        "log1p" => tensor.log1p_(),
        "sqrt" => tensor.sqrt_(),
        "rsqrt" => tensor.rsqrt_(),
        "reciprocal" => tensor.reciprocal_(),
        "abs" => tensor.abs_(),
        "neg" => tensor.neg_(),
        "sign" => tensor.sign_(),
        "sin" => tensor.sin_(),
        "cos" => tensor.cos_(),
        "tan" => tensor.tan_(),
        "asin" => tensor.asin_(),
        "acos" => tensor.acos_(),
        "atan" => tensor.atan_(),
        "sinh" => tensor.sinh_(),
        "cosh" => tensor.cosh_(),
        "tanh" => tensor.tanh_(),
        "asinh" => tensor.asinh_(),
        "acosh" => tensor.acosh_(),
        "atanh" => tensor.atanh_(),
        "erf" => tensor.erf_(),
        "erfc" => tensor.erfc_(),
        "sigmoid" => tensor.sigmoid_(),
        "silu" => tensor.silu_(),
        "gelu" => tensor.gelu_(GeluApproximation::Erf),
        "relu" => tensor.relu_(),
        "leaky_relu" => tensor.leaky_relu_(LEAKY_RELU_SLOPE),
        "clamp" => tensor.clamp_(CLAMP_MIN, CLAMP_MAX),
        _ => return Err(format!("unknown exhaustive family {family}")),
    };

    match result {
        Ok(()) => tensor
            .to_vec::<f32>()
            .map(Ok)
            .map_err(|error| error.to_string()),
        Err(error) => Ok(Err((Some(error.kind()), error.to_string()))),
    }
}

struct LaneLocal {
    max_ulp: u32,
    tested: u64,
    unresolved: u64,
    class_failures: u64,
    outside_domain: u64,
    shards: u32,
    bitwise: u64,
    wall_ns: u64,
    histogram: [u64; 5],
    unresolved_bits: Vec<u32>,
    examples: Vec<u32>,
}

impl LaneLocal {
    fn new() -> Self {
        Self {
            max_ulp: 0,
            tested: 0,
            unresolved: 0,
            class_failures: 0,
            outside_domain: 0,
            shards: 0,
            bitwise: 0,
            wall_ns: 0,
            histogram: [0; 5],
            unresolved_bits: Vec::new(),
            examples: Vec::new(),
        }
    }

    fn add(&mut self, count: u64, score: &ChunkScore) {
        self.shards += 1;
        self.tested += count;
        self.max_ulp = self.max_ulp.max(score.max_ulp);
        self.unresolved += score.unresolved;
        self.class_failures += score.class_failures;
        self.outside_domain += score.outside_domain;
        let hist = score.histogram;
        for (slot, value) in self.histogram.iter_mut().zip([
            hist.exact,
            hist.one,
            hist.two,
            hist.up_to_four,
            hist.above_four,
        ]) {
            *slot += value;
        }
        self.unresolved_bits
            .extend_from_slice(&score.unresolved_bits);
    }

    fn merge(&mut self, other: Self) {
        self.max_ulp = self.max_ulp.max(other.max_ulp);
        self.tested += other.tested;
        self.unresolved += other.unresolved;
        self.class_failures += other.class_failures;
        self.outside_domain += other.outside_domain;
        self.shards += other.shards;
        self.bitwise += other.bitwise;
        self.wall_ns += other.wall_ns;

        for (slot, value) in self.histogram.iter_mut().zip(other.histogram) {
            *slot += value;
        }
        self.unresolved_bits.extend(other.unresolved_bits);

        for bits in other.examples {
            if self.examples.len() < EXAMPLE_CAP {
                self.examples.push(bits);
            }
        }
    }

    fn report(&self, family: &'static str, isa: ForcedIsa) -> ExhaustiveReport {
        let kernel = kernel_name(family, isa);
        ExhaustiveReport {
            operation: family,
            tested_count: self.tested,
            shard_count: self.shards,
            max_ulp: self.max_ulp,
            unresolved_oracle: self.unresolved,
            class_failures: self.class_failures,
            outside_domain: self.outside_domain,
            complete: self.tested == DOMAIN
                && self.unresolved == 0
                && self.bitwise == 0
                && self.class_failures == 0,
            contract_identity: super::exhaustive_unary::UNARY_EXHAUSTIVE
                .iter()
                .find(|(name, ..)| *name == family)
                .map_or("unary@f32/exhaustive-tensor-v1", |(.., identity)| *identity),
            ulp_histogram: super::ulp::UlpHistogram {
                exact: self.histogram[0],
                one: self.histogram[1],
                two: self.histogram[2],
                up_to_four: self.histogram[3],
                above_four: self.histogram[4],
            },
            wall_time_ns: self.wall_ns,
            kernel,
            isa: isa.label().to_string(),
            unresolved_inputs: self.unresolved_bits.clone(),
            bitwise_mismatch_count: self.bitwise,
            bitwise_examples: self.examples.clone(),
            inplace_mismatch_count: 0,
            artifact_sha256: String::new(),
        }
    }
}
