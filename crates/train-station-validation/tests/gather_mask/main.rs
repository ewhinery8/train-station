//! `gather`, `index_select`, `masked_select` and `masked_fill_` against LibTorch 2.14.
//!
//! Every row runs in the candidate and the reference worker. A value row must
//! return the same shape, the same output bytes and, when seeded, the same
//! gradient bytes (NaN lanes compare as a class: the payload of a NaN produced
//! by `inf - inf` is the hardware's). A failure row must fail in both workers
//! with the same typed operation error, and the candidate must leave its
//! inputs unchanged. The rows are the checks for the gather and mask operations:
//! out-of-range, negative and tail indices, duplicate indices, strided and
//! transposed indices and masks, broadcast masks, empty and full masks, rank
//! zero, I64 and Bool sources, and indices that F32 cannot hold.

#[path = "../common/mod.rs"]
mod common;
mod rows;
mod rows_masks;
mod rows_select;

use train_station_validation::correctness::oracle::{
    OracleStatus, TypedInputs, score_forward_typed,
};
use train_station_validation::worker::{ProtocolLimits, WorkerRole};

use common::selection_rows::{
    Case, Expect, Observed, Outcome, bool_in, f32_in, i64_in, row, run, words, worker,
};
use common::{candidate_bin, f32_bytes, reference_bin};

fn f32_words(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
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

fn same_observed(pair: (&Observed, &Observed), float: bool, name: &str) {
    let (got, want) = pair;
    assert_eq!(got.shape, want.shape, "{name} shape");
    assert!(same(&got.values, &want.values, float), "{name} values");
    assert_eq!(got.grads.len(), want.grads.len(), "{name} gradient slots");
    for (slot, (ours, theirs)) in got.grads.iter().zip(&want.grads).enumerate() {
        assert_eq!(ours.0, theirs.0, "{name} gradient {slot} shape");
        assert!(
            same(&ours.1, &theirs.1, true),
            "{name} gradient {slot} values"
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

fn value_rows() -> Vec<Case> {
    let mut all = rows::gather_rows();
    all.extend(rows_select::index_select_rows());
    all.extend(rows_masks::masked_select_rows());
    all.extend(rows_masks::masked_fill_rows());
    all
}

fn failure_rows() -> Vec<Case> {
    let mut all = rows::gather_failures();
    all.extend(rows_select::index_select_failures());
    all.extend(rows_masks::masked_select_failures());
    all.extend(rows_masks::masked_fill_failures());
    all
}

#[test]
#[allow(clippy::print_stdout)] // the row counts are evidence
fn selection_values_and_gradients_match_libtorch() {
    let limits = ProtocolLimits::DEFAULT;
    let mut candidate = worker(&candidate_bin(), WorkerRole::Candidate, limits);
    let mut reference = worker(&reference_bin(), WorkerRole::Reference, limits);

    let (mut passed, mut graded) = (0usize, 0usize);
    let all = value_rows();

    for case in &all {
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
        same_observed((got, want), float, case.name);
        assert!(
            case.seed.is_none() || !got.grads.is_empty(),
            "{} returned no gradient",
            case.name
        );

        graded += usize::from(case.seed.is_some());
        passed += 1;
    }

    println!("selection rows compared with LibTorch: {passed} (seeded: {graded})");
    assert_eq!(passed, all.len());

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

#[test]
#[allow(clippy::print_stdout)] // the row counts are evidence
fn selection_failures_match_libtorch() {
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

    println!(
        "selection failure rows compared with LibTorch: {}",
        all.len()
    );

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

/// Elements of the large source: past the point where F32 stops counting by one.
const LARGE: usize = (1 << 24) + 16;
/// Positions that F32 would round to a neighbour: odd above `2^24`, and the last.
const FAR: [i64; 4] = [16_777_217, 16_777_219, 16_777_231, 0];

fn large_source() -> Vec<f32> {
    // Consecutive bit patterns: every element distinct, so a neighbour is detectable.
    (0..LARGE)
        .map(|index| f32::from_bits(0x3f80_0000 + index as u32))
        .collect()
}

fn pick(source: &[f32]) -> Vec<f32> {
    FAR.iter().map(|&at| source[at as usize]).collect()
}

#[test]
fn indices_above_two_to_the_24_are_exact_and_match_libtorch() {
    let limits = ProtocolLimits::scaled(512 * 1024 * 1024);
    let mut candidate = worker(&candidate_bin(), WorkerRole::Candidate, limits);
    let mut reference = worker(&reference_bin(), WorkerRole::Reference, limits);

    let source = large_source();
    let expected = f32_bytes(&pick(&source));
    let mut mask = vec![0u8; LARGE];

    for &at in &FAR {
        mask[at as usize] = 1;
    }

    let in_order: Vec<f32> = (0..LARGE)
        .filter(|&at| mask[at] != 0)
        .map(|at| source[at])
        .collect();

    let mut seeds = Vec::new();
    for (name, operation, attributes, other, expect) in [
        (
            "large-gather",
            "gather",
            words(&[0]),
            i64_in(&[4], &FAR),
            expected.clone(),
        ),
        (
            "large-index-select",
            "index_select",
            words(&[0]),
            i64_in(&[4], &FAR),
            expected.clone(),
        ),
        (
            "large-masked-select",
            "masked_select",
            Vec::new(),
            bool_in(&[LARGE], &mask),
            f32_bytes(&in_order),
        ),
    ] {
        let count = if operation == "masked_select" {
            in_order.len()
        } else {
            FAR.len()
        };

        let case = row(
            name,
            operation,
            (attributes, vec![f32_in(&[LARGE], &source), other]),
        )
        .seeded(&[count], (0..count).map(|k| 1.0 + k as f32).collect());

        let (Outcome::Done(got), Outcome::Done(want)) = (
            run(&mut candidate, &case, limits),
            run(&mut reference, &case, limits),
        ) else {
            panic!("{name} did not run in both workers");
        };

        assert_eq!(got.values, expect, "{name} candidate reads the named slots");
        same_observed((&got, &want), true, name);
        seeds.push((name, got));
    }

    // The gradient lands on the named slots, none of their F32 neighbours.
    let (_, gather) = &seeds[0];
    let grad = f32_words(&gather.grads[0].1);
    assert_eq!(
        (grad[16_777_217], grad[16_777_216], grad[16_777_218]),
        (1.0, 0.0, 0.0)
    );
    assert_eq!((grad[16_777_219], grad[16_777_220]), (2.0, 0.0));
    assert_eq!((grad[16_777_231], grad[0]), (3.0, 4.0));
    check_oracle_gate(&source, &gather.values);

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

/// The accuracy oracle reads the exact integers, so it accepts the named slots and
/// rejects the slots an F32 round trip of the index would have read.
fn check_oracle_gate(source: &[f32], candidate: &[u8]) {
    let index_f32: Vec<f32> = FAR.iter().map(|&at| at as f32).collect();
    let typed = TypedInputs {
        dtypes: vec!["f32", "i64"],
        exact_i64: vec![None, Some(FAR.to_vec())],
    };
    let attributes = words(&[0]);
    let shapes = [vec![LARGE], vec![FAR.len()]];
    let inputs = [source.to_vec(), index_f32.clone()];

    let gate = |bytes: &[u8]| {
        let values = f32_words(bytes);
        score_forward_typed(
            ("gather", &inputs, &shapes, &attributes),
            &typed,
            (&values, Some(bytes)),
        )
        .status()
    };

    assert_eq!(gate(candidate), OracleStatus::Pass);

    // 16_777_231 rounds to 16_777_232, one past the end: clamp so a value can be read.
    let rounded: Vec<f32> = index_f32
        .iter()
        .map(|&at| source[(at as usize).min(source.len() - 1)])
        .collect();
    assert_eq!(gate(&f32_bytes(&rounded)), OracleStatus::Fail);
}
