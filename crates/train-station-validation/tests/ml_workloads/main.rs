//! ML workloads against independently reconstructed LibTorch graphs.
//!
//! The candidate composes the examples' blocks, losses and optimizers; the reference composes
//! the same workload from ATen and `torch::optim` in the native shim. Both import identical
//! generated values and return one packed vector of losses, outputs, gradients, parameters and
//! optimizer state after every update. Verdicts are kept apart: parity with LibTorch, accuracy
//! against LibTorch's own F64 run (a shadow, not the certified oracle), and invariance over
//! the candidate's worker count.
//!
//! Needs explicit worker binaries so the candidate stays free of LibTorch:
//! `TS98_CANDIDATE_WORKER` (built without `libtorch-reference`), `TS98_REFERENCE_WORKER`
//! (defaults to Cargo's test binary) and `TRAIN_STATION_REFERENCE_NATIVE_DIR`.
#![allow(clippy::print_stdout)] // the verdict table is the evidence

mod accumulation;
mod adaptive;
mod batch_schedule;
mod bce;
mod bitwise;
use train_station_validation::ml_workload::budget;
mod class;
mod cnn;
mod cnn_math;
#[path = "../common/mod.rs"]
mod common;
mod data;
mod divergences;
mod embedding;
mod export;
mod group_norm;
mod gru;
mod kl;
mod lifecycle;
mod lstm;
mod mlp;
mod option_rows;
mod package_d;
mod plants;
mod regression;
mod rnn;
mod rows;
mod scopes;
mod timing;
mod transformer;
mod transformer_math;
mod transitions;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use train_station_validation::ml_workload::{
    ABI, Precision, Segment, WorkloadSpec, ping_words, words_to_bytes,
};
use train_station_validation::worker::{
    IsolatedWorker, MathMode, ProtocolLimits, WorkerRole, WorkerSettings,
};

use budget::{A_PRIORI_C, Packs, chosen_factor, judge, named_ratios, needed_factor};
use common::selection_rows::{Case, Expect, Observed, Outcome, run};
use data::Data;
use export::prepare_reference;
use plants::PLANTS;
use rows::{Kind, Row, selected};

const LIMITS: ProtocolLimits = ProtocolLimits::DEFAULT;

/// Worker counts of the invariance comparison: the harness candidate runs one, the wide
/// candidate four. Both are requested through `spawn`; the worker's own schedule is not observed.
const NARROW_WORKERS: u32 = 1;
const WIDE_WORKERS: u32 = 4;

pub struct Harness {
    pub candidate: IsolatedWorker,
    pub reference: IsolatedWorker,
}

pub fn candidate_path() -> PathBuf {
    std::env::var_os("TS98_CANDIDATE_WORKER")
        .map(PathBuf::from)
        .expect("set TS98_CANDIDATE_WORKER to a candidate built without libtorch-reference")
}

pub fn reference_path() -> PathBuf {
    std::env::var_os("TS98_REFERENCE_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_train-station-reference")))
}

pub fn spawn(path: &Path, role: WorkerRole, workers: u32) -> IsolatedWorker {
    let settings =
        WorkerSettings::new(workers, MathMode::Strict, LIMITS).with_timeout_milliseconds(300_000);
    common::worker(path, role, settings)
}

impl Harness {
    fn new() -> Self {
        assert_ne!(
            candidate_path(),
            reference_path(),
            "one binary cannot be both sides"
        );
        Self {
            candidate: spawn(&candidate_path(), WorkerRole::Candidate, NARROW_WORKERS),
            reference: spawn(&reference_path(), WorkerRole::Reference, 1),
        }
    }
}

pub fn execute(
    worker: &mut IsolatedWorker,
    name: &'static str,
    run_of: (&WorkloadSpec, &Data),
) -> Outcome {
    let (spec, data) = run_of;
    let case = Case {
        name,
        operation: "graph_probe",
        attributes: words_to_bytes(&spec.to_words().unwrap()),
        inputs: data.inputs(),
        seed: None,
        expect: Expect::Values,
    };

    run(worker, &case, LIMITS)
}

/// The observed values of a finished run; a failed run fails the test with its message.
fn finished(outcome: Outcome) -> Observed {
    match outcome {
        Outcome::Done(observed) => observed,
        Outcome::Failed { kind, message, .. } => panic!("worker failed ({kind:?}): {message}"),
    }
}

/// The packed F32 values of a finished run.
pub fn values32(outcome: Outcome, expected: usize) -> Vec<f32> {
    let observed = finished(outcome);
    assert_eq!(observed.values.len(), expected * 4, "pack length");
    observed
        .values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn values64(outcome: Outcome, expected: usize) -> Vec<f64> {
    let observed = finished(outcome);
    assert_eq!(observed.values.len(), expected * 8, "shadow pack length");
    observed
        .values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}

/// The reference F32 pack and its F64 shadow for `spec` over `data`.
pub fn reference_runs(
    harness: &mut Harness,
    name: &'static str,
    run_of: (&WorkloadSpec, &Data),
) -> (Vec<f32>, Vec<f64>) {
    reference_only_runs(&mut harness.reference, name, run_of)
}

fn reference_only_runs(
    reference: &mut IsolatedWorker,
    name: &'static str,
    run_of: (&WorkloadSpec, &Data),
) -> (Vec<f32>, Vec<f64>) {
    let (spec, data) = run_of;
    let length = spec.pack_len();
    let single = values32(execute(reference, name, (spec, data)), length);

    let mut shadow_spec = spec.clone();
    shadow_spec.precision = Precision::F64Shadow;
    let shadow = values64(execute(reference, name, (&shadow_spec, data)), length);

    (single, shadow)
}

/// A row after its reference-only phase.
struct Prepared {
    row: Row,
    data: Data,
    seed: u64,
    layout: Vec<Segment>,
    reference: Vec<f32>,
    shadow: Vec<f64>,
    smallest_gradient: Option<f64>,
}

/// Picks the first pre-registered seed whose shadow passes the conditioning guard (adaptive-optimizer rows)
/// and runs the reference on it. No candidate output is involved.
fn prepare(harness: &mut Harness, row: Row) -> Prepared {
    prepare_reference(&mut harness.reference, row)
}

fn calibrate(prepared: &[Prepared]) -> HashMap<Kind, f64> {
    let mut needed: HashMap<Kind, f64> = HashMap::new();

    for item in prepared {
        let value =
            needed_factor(&item.layout, &item.reference, &item.shadow).unwrap_or_else(|| {
                panic!(
                    "harness_error: {} reference differs from the shadow in an exact group",
                    item.row.name
                )
            });
        println!("calibration {:<24} needs C >= {value:.3}", item.row.name);

        if item.row.invariance_only {
            continue; // reported, but it is not a parity row and does not choose C
        }

        let entry = needed.entry(item.row.kind()).or_insert(0.0);
        *entry = entry.max(value);
    }

    needed
        .into_iter()
        .map(|(kind, value)| (kind, chosen_factor(value)))
        .collect()
}

/// Candidate verdicts of every row: parity, accuracy shadow, invariance. Returns failures.
fn candidate_phase(
    harness: &mut Harness,
    prepared: &[Prepared],
    factors: &HashMap<Kind, f64>,
) -> (Vec<String>, HashMap<&'static str, Vec<f32>>) {
    let mut wide = spawn(&candidate_path(), WorkerRole::Candidate, WIDE_WORKERS);
    let mut failures = Vec::new();
    let mut packs = HashMap::new();

    println!(
        "row | seed | C | segments | cells | parity fail/worst | candidate-vs-shadow fail/worst | reference-vs-shadow fail/worst | invariance drift/B bitwise | ulp exact,1,2,<=4,>4"
    );

    for item in prepared {
        let name = item.row.name;
        let factor = if item.row.invariance_only {
            A_PRIORI_C
        } else {
            factors[&item.row.kind()]
        };
        let length = item.layout.iter().map(|segment| segment.len).sum();

        let candidate = values32(
            execute(&mut harness.candidate, name, (&item.row.spec, &item.data)),
            length,
        );
        let wide_pack = values32(
            execute(&mut wide, name, (&item.row.spec, &item.data)),
            length,
        );

        let verdict = judge(
            &item.layout,
            Packs {
                candidate: &candidate,
                reference: &item.reference,
                shadow: &item.shadow,
            },
            factor,
        );
        let drift = judge(
            &item.layout,
            Packs {
                candidate: &wide_pack,
                reference: &candidate,
                shadow: &item.shadow,
            },
            factor,
        );

        let drift_ratio = drift.worst(|cell| cell.parity) * 2.0;
        let unequal_bits = bitwise::first_difference(name, &candidate, &wide_pack);
        let bitwise = unequal_bits.is_none();
        failures.extend(unequal_bits);

        if item.row.invariance_only {
            println!(
                "{name} | invariance only | {} segments | {} candidate values | drift {drift_ratio:.3} B | bitwise {bitwise}",
                item.layout.len(),
                candidate.len()
            );
            if drift_ratio > 1.0 {
                failures.push(format!("{name}: invariance drift {drift_ratio:.3} B"));
            }
            continue;
        }

        let histogram = verdict.histogram;
        println!(
            "{name} | {} | {factor} | {} | {} | {}/{:.3} | {}/{:.3} | {}/{:.3} | {drift_ratio:.3} {bitwise} | {},{},{},{},{}",
            item.seed,
            item.layout.len(),
            verdict.cells.len(),
            verdict.parity_failures(),
            verdict.worst(|cell| cell.parity),
            verdict.candidate_failures(),
            verdict.worst(|cell| cell.candidate),
            verdict.reference_failures(),
            verdict.worst(|cell| cell.reference),
            histogram.exact,
            histogram.one,
            histogram.two,
            histogram.up_to_four,
            histogram.above_four,
        );

        for cell in &verdict.cells {
            if cell.parity > 1.0 || cell.candidate > 1.0 || cell.reference > 1.0 {
                failures.push(format!(
                    "{name} step {} {}: parity {:.3} candidate {:.3} reference {:.3}",
                    cell.step,
                    cell.group.name(),
                    cell.parity,
                    cell.candidate,
                    cell.reference
                ));
            }
        }

        if drift_ratio > 1.0 {
            failures.push(format!("{name}: invariance drift {drift_ratio:.3} B"));
        }

        packs.insert(name, candidate);
    }

    (failures, packs)
}

/// Reference-only one-word faults must exceed the budget in their expected group.
fn plant_phase(
    harness: &mut Harness,
    prepared: &[Prepared],
    state: (&HashMap<Kind, f64>, &HashMap<&'static str, Vec<f32>>),
) -> Vec<String> {
    let (factors, packs) = state;
    let mut failures = Vec::new();

    for plant in &PLANTS {
        let Some(base) = prepared.iter().find(|item| item.row.name == plant.base) else {
            continue;
        };

        let mut spec = base.row.spec.clone();
        (plant.change)(&mut spec);
        let mut data = base.data.clone();
        if let Some(alter) = plant.data {
            alter(&base.row.spec, &mut data);
        }

        // The reference packs the shapes of the spec without a pooling option its recipe drops.
        let computed = plants::as_computed(&spec);
        let length = computed.pack_len();

        let planted = values32(
            execute(&mut harness.reference, plant.name, (&spec, &data)),
            length,
        );

        let ratios = named_ratios(
            (&base.layout, &packs[plant.base]),
            (&computed.layout(), &planted),
            (&base.shadow, factors[&base.row.kind()]),
        );

        let worst = ratios
            .get(&(0, plant.expected))
            .copied()
            .into_iter()
            .chain((1..=spec.steps).filter_map(|step| ratios.get(&(step, plant.expected)).copied()))
            .fold(0.0, f64::max);

        println!(
            "plant {:<24} on {:<22} {} worst {worst:.1} B",
            plant.name,
            plant.base,
            plant.expected.name()
        );

        if worst <= 1.0 {
            failures.push(format!(
                "planted {} stays inside the budget in {}",
                plant.name,
                plant.expected.name()
            ));
        }
    }

    failures
}

#[test]
fn the_reference_shim_answers_the_ping() {
    let mut reference = spawn(&reference_path(), WorkerRole::Reference, 1);

    let case = Case {
        name: "ping",
        operation: "graph_probe",
        attributes: words_to_bytes(&ping_words()),
        inputs: Vec::new(),
        seed: None,
        expect: Expect::Values,
    };

    match run(&mut reference, &case, LIMITS) {
        Outcome::Done(observed) => {
            let answer = values32(Outcome::Done(observed), 1);
            assert_eq!(answer, [ABI as f32], "wire revision of the native shim");
            println!("ping answered {answer:?}");
        }
        Outcome::Failed { message, .. } => panic!(
            "the native shim does not know the workload recipe ({message}): rebuild target/validation-native"
        ),
    }
}

#[test]
fn the_candidate_binary_does_not_link_libtorch() {
    let bytes = std::fs::read(candidate_path()).unwrap();
    let needle = b"libtorch_cpu";
    assert!(!bytes.windows(needle.len()).any(|window| window == needle));
}

#[test]
fn workloads_match_libtorch() {
    let mut harness = Harness::new();
    let prepared: Vec<Prepared> = selected()
        .into_iter()
        .map(|row| prepare(&mut harness, row))
        .collect();

    let factors = calibrate(&prepared);
    let mut failures = Vec::new();
    for (kind, factor) in &factors {
        println!("chosen C {kind:?} = {factor}");
        if *factor != A_PRIORI_C {
            failures.push(format!(
                "calibration: {kind:?} needs C = {factor} above the a priori {A_PRIORI_C}"
            ));
        }
    }

    let (candidate_failures, packs) = candidate_phase(&mut harness, &prepared, &factors);
    failures.extend(candidate_failures);
    failures.extend(transitions::phase(&prepared, &packs));
    failures.extend(adaptive::check(&prepared, &packs));
    failures.extend(cnn::check(&prepared, &packs));
    failures.extend(regression::check(&mut harness, &prepared, &packs));
    failures.extend(bce::check(&mut harness, &prepared, &packs));
    failures.extend(kl::check(&mut harness, &prepared, &packs));
    failures.extend(embedding::check(&mut harness, &prepared, &packs));
    failures.extend(group_norm::check(&mut harness, &prepared, &packs));
    failures.extend(rnn::check(&mut harness, &prepared, &packs));
    failures.extend(gru::check(&mut harness, &prepared, &packs));
    failures.extend(lstm::check(&mut harness, &prepared, &packs));
    failures.extend(transformer::check(&mut harness, &prepared, &packs));
    failures.extend(class::check(&prepared, &packs));
    failures.extend(plant_phase(&mut harness, &prepared, (&factors, &packs)));
    failures.extend(accumulation::check(
        &mut harness,
        &prepared,
        (&factors, &packs),
    ));
    failures.extend(divergences::run(&mut harness, &prepared));

    for item in &prepared {
        if let Some(smallest) = item.smallest_gradient {
            println!(
                "guard {} smallest (|g| + eps)/(uS) = {smallest:.0}",
                item.row.name
            );
        }
    }

    let plants = PLANTS
        .iter()
        .filter(|plant| prepared.iter().any(|item| item.row.name == plant.base))
        .count();

    println!(
        "phases: calibration rows {}, worker comparisons {}, plants {plants}, accumulation {}",
        prepared.len(),
        prepared.len(),
        usize::from(
            prepared
                .iter()
                .any(|item| item.row.name == "mlp_accumulate_unequal")
        )
    );

    let groups: usize = prepared.iter().map(|item| item.layout.len()).sum();
    println!(
        "rows {} segments {groups} failures {}",
        prepared.len(),
        failures.len()
    );

    for failure in &failures {
        println!("FAIL {failure}");
    }

    assert!(failures.is_empty(), "{} verdict failures", failures.len());
}
