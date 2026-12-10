//! Exhaustive F32 unary coverage (explicit harness mode).

use std::thread;

use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use crate::correctness::oracle::types::{ExhaustiveReport, SignedZeroRule};
use crate::correctness::oracle::ulp::{UlpHistogram, ulp_distance};
use crate::{SquareValidation, ValidationError, ValidationErrorKind, ValidationOperation};

pub(super) const DOMAIN: u64 = 1u64 << 32;
const CHUNK: u32 = 1 << 20;

/// Verdict tallies for one disjoint chunk of bit patterns.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(super) struct ChunkScore {
    pub max_ulp: u32,
    /// Oracle uncertainty band admits both a pass and a fail.
    pub unresolved: u64,
    /// Class mismatch against every admissible oracle endpoint.
    pub class_failures: u64,
    /// Inputs outside the mathematical domain, scored against the oracle's IEEE result.
    pub outside_domain: u64,
    pub histogram: UlpHistogram,
    /// Inputs whose enclosure still contains an f32 midpoint after the tiebreak.
    pub unresolved_bits: Vec<u32>,
}

/// One exhaustive run: operation identity plus its chunk scorer.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExhaustiveSpec {
    pub operation: &'static str,
    pub contract_identity: &'static str,
    pub scorer: fn(&'static str, &[f32]) -> Result<ChunkScore, String>,
}

#[derive(Default)]
struct Tally {
    max_ulp: u32,
    tested: u64,
    unresolved: u64,
    class_failures: u64,
    outside_domain: u64,
    shards: u32,
    histogram: [u64; 5],
    unresolved_bits: Vec<u32>,
}

impl Tally {
    fn add(&mut self, count: u64, score: &ChunkScore) {
        self.shards += 1;
        self.tested += count;
        self.max_ulp = self.max_ulp.max(score.max_ulp);
        self.unresolved += score.unresolved;
        self.class_failures += score.class_failures;
        self.outside_domain += score.outside_domain;
        self.unresolved_bits
            .extend_from_slice(&score.unresolved_bits);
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
    }

    fn merge(&mut self, other: Self) {
        self.max_ulp = self.max_ulp.max(other.max_ulp);
        self.tested += other.tested;
        self.unresolved += other.unresolved;
        self.class_failures += other.class_failures;
        self.outside_domain += other.outside_domain;
        self.shards += other.shards;

        for (slot, value) in self.histogram.iter_mut().zip(other.histogram) {
            *slot += value;
        }

        self.unresolved_bits.extend(other.unresolved_bits);
    }

    fn report(&self, spec: ExhaustiveSpec) -> ExhaustiveReport {
        ExhaustiveReport {
            operation: spec.operation,
            tested_count: self.tested,
            shard_count: self.shards,
            max_ulp: self.max_ulp,
            unresolved_oracle: self.unresolved,
            class_failures: self.class_failures,
            outside_domain: self.outside_domain,
            complete: self.tested == DOMAIN && self.unresolved == 0,
            contract_identity: spec.contract_identity,
            ulp_histogram: UlpHistogram {
                exact: self.histogram[0],
                one: self.histogram[1],
                two: self.histogram[2],
                up_to_four: self.histogram[3],
                above_four: self.histogram[4],
            },
            wall_time_ns: 0,
            kernel: String::new(),
            isa: String::new(),
            unresolved_inputs: self.unresolved_bits.clone(),
            bitwise_mismatch_count: 0,
            bitwise_examples: Vec::new(),
            inplace_mismatch_count: 0,
            artifact_sha256: String::new(),
        }
    }
}

/// All \(2^{32}\) F32 bit patterns in disjoint `CHUNK` ranges on per-worker runtimes.
///
/// One 16 GiB tensor is never allocated; each worker owns its runtime and chunk buffer.
pub(super) fn run_exhaustive(
    spec: ExhaustiveSpec,
    workers: usize,
) -> Result<ExhaustiveReport, ValidationError> {
    let started = std::time::Instant::now();
    let workers = workers.max(1);
    let mut parts = Vec::with_capacity(workers);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            handles.push(scope.spawn(move || {
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .and_then(|builder| builder.build())
                    .map_err(|err| err.to_string())?;
                let mut tally = Tally::default();
                let mut inputs = Vec::with_capacity(CHUNK as usize);
                let mut start = worker as u64 * u64::from(CHUNK);

                while start < DOMAIN {
                    let end = (start + u64::from(CHUNK)).min(DOMAIN);
                    inputs.clear();
                    inputs.extend((start..end).map(|bits| f32::from_bits(bits as u32)));
                    let score = runtime.enter(|| (spec.scorer)(spec.operation, &inputs))?;
                    tally.add(end - start, &score);
                    start += workers as u64 * u64::from(CHUNK);
                }

                Ok::<Tally, String>(tally)
            }));
        }

        for handle in handles {
            parts.push(handle.join().expect("exhaustive worker"));
        }
    });

    let mut tally = Tally::default();
    for part in parts {
        tally.merge(
            part.map_err(|message| ValidationError::new(ValidationErrorKind::Setup, message))?,
        );
    }
    let mut report = tally.report(spec);
    report.wall_time_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);

    Ok(report)
}

/// Exhaustive square: all \(2^{32}\) F32 bit patterns through [`Tensor::square`].
///
/// Runs the validation worker's candidate entry (`SquareValidation::candidate`) and scores
/// output bits against `f32((x as f64)*(x as f64))`, which is exact before the one rounding.
pub fn exhaustive_square(workers: usize) -> Result<ExhaustiveReport, ValidationError> {
    run_exhaustive(
        ExhaustiveSpec {
            operation: "square",
            contract_identity: "square@f32/exhaustive-tensor-square-v2",
            scorer: score_square_chunk,
        },
        workers,
    )
}

/// Run shipped `square` on one chunk and ULP-score against the F64 oracle.
pub(super) fn score_square_chunk(_: &'static str, inputs: &[f32]) -> Result<ChunkScore, String> {
    let tensor = Tensor::from_iter(inputs.iter().copied(), &[inputs.len()])
        .map_err(|error| error.to_string())?;
    let outputs = SquareValidation::candidate(&(), &[tensor]).map_err(|error| error.to_string())?;
    let candidate = outputs
        .first()
        .ok_or_else(|| "square produced no output".to_string())?
        .to_vec::<f32>()
        .map_err(|error| error.to_string())?;

    if candidate.len() != inputs.len() {
        return Err("square output length mismatch".to_string());
    }

    let mut score = ChunkScore::default();
    for (x, cand) in inputs.iter().zip(&candidate) {
        let rounded = ((*x as f64) * (*x as f64)) as f32;
        match ulp_distance(*cand, rounded, SignedZeroRule::Exact) {
            Some(ulp) => {
                score.histogram.record(ulp);
                score.max_ulp = score.max_ulp.max(ulp);
            }
            None => score.class_failures += 1,
        }
    }

    Ok(score)
}
