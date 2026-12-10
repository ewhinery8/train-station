//! `scatter`, `scatter_add` and `masked_scatter_` against LibTorch 2.14.
//!
//! Every row runs in the candidate and the reference worker. A value row must
//! return the same shape, the same output bytes and, when seeded, the same
//! gradient bytes (NaN lanes compare as a class: the payload of a NaN produced
//! by `inf - inf` is the hardware's). A failure row must fail in both workers
//! with the same typed operation error, and the candidate must leave its inputs
//! unchanged.
//!
//! One gradient is deliberately not LibTorch's. For `scatter` with several
//! writers to one destination, ATen gathers the destination's cotangent to every
//! writer; here only the last logical writer receives it and the overwritten
//! writes get `+0`. A row with `winner` compares the target gradient
//! with LibTorch and the source gradient with the definition's expected bytes.

#[path = "../common/mod.rs"]
mod common;
mod rows_add;
mod rows_masked;
mod rows_scatter;

use train_station_validation::worker::{ProtocolLimits, WorkerRole};

use common::selection_rows::{self, Case, Expect, Observed, Outcome, run, worker};
use common::{candidate_bin, f32_bytes, reference_bin};

/// A value row, and the source gradient the definition names when it differs from ATen's.
pub struct Row {
    pub case: Case,
    pub winner: Option<Vec<f32>>,
}

/// Equal bytes, or equal up to the payload of NaN lanes when the bytes are F32.
fn same(left: &[u8], right: &[u8], float: bool) -> bool {
    if left == right {
        return true;
    }

    let word = |chunk: &[u8; 4]| f32::from_le_bytes(*chunk);
    float
        && left.len() == right.len()
        && left
            .as_chunks::<4>()
            .0
            .iter()
            .zip(right.as_chunks::<4>().0)
            .all(|(left, right)| {
                let (left, right) = (word(left), word(right));
                left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
            })
}

fn same_observed(row: &Row, pair: (&Observed, &Observed), float: bool) {
    let (got, want) = pair;
    let name = row.case.name;

    assert_eq!(got.shape, want.shape, "{name} shape");
    assert!(same(&got.values, &want.values, float), "{name} values");
    assert_eq!(got.grads.len(), want.grads.len(), "{name} gradient slots");

    for (slot, (ours, theirs)) in got.grads.iter().zip(&want.grads).enumerate() {
        if slot == 2 && row.winner.is_some() {
            continue;
        }
        assert_eq!(ours.0, theirs.0, "{name} gradient {slot} shape");
        assert!(
            same(&ours.1, &theirs.1, true),
            "{name} gradient {slot} values"
        );
    }

    if let Some(expected) = &row.winner {
        let source = &got.grads[2];
        assert!(
            same(&source.1, &f32_bytes(expected), true),
            "{name} source gradient is the last writer's only"
        );

        // The divergence is real: ATen credits the overwritten writes too.
        assert!(
            !same(&source.1, &want.grads[2].1, true),
            "{name} would not need a divergence if ATen agreed"
        );
    }
}

fn failure_of(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Done(_) => "ran".to_string(),
        Outcome::Failed { kind, message, .. } => {
            format!("{kind:?}: {}", message.lines().next().unwrap_or(""))
        }
    }
}

fn value_rows() -> Vec<Row> {
    let mut all = rows_scatter::scatter_rows();
    all.extend(rows_add::scatter_add_rows());
    all.extend(rows_masked::masked_scatter_rows());
    all
}

fn failure_rows() -> Vec<Case> {
    let mut all = rows_add::failures("scatter", "scatter");
    all.extend(rows_add::failures("scatter_add", "scatter-add"));
    all.extend(rows_masked::masked_scatter_failures());
    all
}

#[test]
#[allow(clippy::print_stdout)] // the row counts are evidence
fn scatter_values_and_gradients_match_libtorch() {
    let limits = ProtocolLimits::DEFAULT;

    let mut candidate = worker(&candidate_bin(), WorkerRole::Candidate, limits);
    let mut reference = worker(&reference_bin(), WorkerRole::Reference, limits);

    let (mut passed, mut graded, mut winners) = (0usize, 0usize, 0usize);
    let all = value_rows();

    for row in &all {
        let case = &row.case;
        let (got, want) = (
            run(&mut candidate, case, limits),
            run(&mut reference, case, limits),
        );

        let (Outcome::Done(got), Outcome::Done(want)) = (&got, &want) else {
            panic!(
                "{} did not run in both workers: candidate {:?}, reference {:?}",
                case.name,
                failure_of(&got),
                failure_of(&want)
            );
        };

        let float = case.inputs[0].dtype == "f32";
        same_observed(row, (got, want), float);
        assert!(
            case.seed.is_none() || !got.grads.is_empty(),
            "{} returned no gradient",
            case.name
        );

        graded += usize::from(case.seed.is_some());
        winners += usize::from(row.winner.is_some());
        passed += 1;
    }

    println!(
        "scatter rows compared with LibTorch: {passed} (seeded: {graded}, last-writer source gradient: {winners})"
    );

    assert_eq!(passed, all.len());

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

#[test]
#[allow(clippy::print_stdout)] // the row counts are evidence
fn scatter_failures_match_libtorch() {
    let limits = ProtocolLimits::DEFAULT;

    let mut candidate = worker(&candidate_bin(), WorkerRole::Candidate, limits);
    let mut reference = worker(&reference_bin(), WorkerRole::Reference, limits);

    let all = failure_rows();

    for case in &all {
        let Expect::Error(kind) = case.expect else {
            panic!("{} is not a failure row", case.name);
        };

        for (who, worker) in [("candidate", &mut candidate), ("reference", &mut reference)] {
            match run(worker, case, limits) {
                Outcome::Failed {
                    kind: got,
                    message,
                    atomic,
                } => {
                    assert_eq!(got, Some(kind), "{} {who}: {message}", case.name);
                    assert!(atomic, "{} {who} changed an input", case.name);
                }
                Outcome::Done(_) => panic!("{} {who} did not fail", case.name),
            }
        }
    }

    println!("scatter failure rows compared with LibTorch: {}", all.len());

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

/// Elements of the large target: past the point where F32 stops counting by one.
const LARGE: usize = (1 << 24) + 16;
/// Positions that F32 would round to a neighbour: odd above `2^24`.
const FAR: [i64; 3] = [16_777_217, 16_777_219, 16_777_231];

#[test]
fn indices_above_two_to_the_24_are_exact_and_match_libtorch() {
    let limits = ProtocolLimits::scaled(512 * 1024 * 1024);
    let mut candidate = worker(&candidate_bin(), WorkerRole::Candidate, limits);
    let mut reference = worker(&reference_bin(), WorkerRole::Reference, limits);

    let case = selection_rows::row(
        "large-scatter",
        "scatter",
        (
            selection_rows::words(&[0]),
            vec![
                selection_rows::bool_expanded(0, LARGE),
                selection_rows::i64_in(&[3], &FAR),
                selection_rows::bool_in(&[3], &[1, 1, 1]),
            ],
        ),
    );

    let (Outcome::Done(got), Outcome::Done(want)) = (
        run(&mut candidate, &case, limits),
        run(&mut reference, &case, limits),
    ) else {
        panic!("the large scatter did not run in both workers");
    };

    assert_eq!(got.values.len(), LARGE);
    for (at, byte) in got.values.iter().enumerate() {
        assert_eq!(
            *byte,
            u8::from(FAR.contains(&(at as i64))),
            "candidate writes exactly the named slots, none of their F32 neighbours (byte {at})"
        );
    }

    assert!(got.values == want.values, "LibTorch writes the same slots");

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}
