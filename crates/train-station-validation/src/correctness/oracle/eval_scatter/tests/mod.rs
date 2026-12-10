//! Hand-derived scatter cases and planted faults through the real scoring gates.
//!
//! Expectations are written out from the definitions, not computed by the kernels.

use super::{ASCENDING_F32, forward, vjp, writes};
use crate::correctness::oracle::eval_select::{SELECT_EXACT, TypedInputs};
use crate::correctness::oracle::{OracleStatus, score_forward_typed, score_vjp_typed};

fn axis(dim: i64) -> Vec<u8> {
    dim.to_le_bytes().to_vec()
}

fn widen(rows: &[&[f32]]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|value| f64::from(*value)).collect())
        .collect()
}

fn f32_inputs(rows: &[&[f32]]) -> Vec<Vec<f32>> {
    rows.iter().map(|row| row.to_vec()).collect()
}

fn values(family: &str, rows: &[&[f32]], shapes: &[Vec<usize>], attributes: &[u8]) -> Vec<f64> {
    forward(
        family,
        &widen(rows),
        shapes,
        attributes,
        &TypedInputs::default(),
    )
    .expect("defined case")
    .values
}

#[test]
fn scatter_and_scatter_add_follow_the_definition() {
    // Slot 1 is named by the first two writes, slot 0 by the third.
    let rows: [&[f32]; 3] = [&[1.0, 2.0, 3.0], &[1.0, 1.0, 0.0], &[10.0, 20.0, 30.0]];
    let shapes = [vec![3], vec![3], vec![3]];
    assert_eq!(
        values("scatter", &rows, &shapes, &axis(0)),
        [30.0, 20.0, 3.0],
        "the last logical write wins"
    );
    assert_eq!(
        values("scatter_add", &rows, &shapes, &axis(0)),
        [31.0, 32.0, 3.0]
    );
    // Along dim 1 of a matrix each row is its own column; the source may be larger.
    let matrix: [&[f32]; 3] = [
        &[0.0, 0.0, 0.0, 0.0],
        &[2.0, 2.0, 0.0, 1.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ];
    let shapes = [vec![2, 2], vec![2, 2], vec![2, 4]];
    // The index value 2 is out of range for a width of 2: outside the definition.
    assert!(
        forward(
            "scatter",
            &widen(&matrix),
            &shapes,
            &axis(1),
            &TypedInputs::default()
        )
        .is_none()
    );
    let matrix: [&[f32]; 3] = [
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 0.0, 1.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ];
    // Index [[1, 1], [0, 1]] reads the top-left corner of the [2, 4] source: row 0 writes
    // slot 1 twice (the second, 2, wins); row 1 writes slot 0 with 5 and slot 1 with 6.
    assert_eq!(
        values("scatter", &matrix, &shapes, &axis(1)),
        [0.0, 2.0, 5.0, 6.0]
    );
}

#[test]
fn masked_scatter_hands_out_the_source_in_order() {
    let rows: [&[f32]; 3] = [
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 0.0, 1.0, 1.0],
        &[9.0, 8.0, 7.0, 6.0],
    ];
    let shapes = [vec![4], vec![4], vec![4]];
    assert_eq!(
        values("masked_scatter", &rows, &shapes, &[]),
        [9.0, 2.0, 8.0, 7.0]
    );
    // A mask that expands onto the target counts its repeats.
    let broadcast: [&[f32]; 3] = [&[0.0; 4], &[0.0, 1.0], &[5.0, 6.0, 7.0]];
    assert_eq!(
        values(
            "masked_scatter",
            &broadcast,
            &[vec![2, 2], vec![2], vec![3]],
            &[]
        ),
        [0.0, 5.0, 0.0, 6.0]
    );
    // Too few source elements, or a mask larger than the target, are not defined.
    let short: [&[f32]; 3] = [&[0.0; 3], &[1.0, 1.0, 1.0], &[1.0, 2.0]];
    assert!(
        forward(
            "masked_scatter",
            &widen(&short),
            &[vec![3], vec![3], vec![2]],
            &[],
            &TypedInputs::default()
        )
        .is_none()
    );
}

#[test]
fn writes_reject_what_the_operation_rejects() {
    let shapes = [vec![2], vec![1], vec![1]];
    assert!(writes(&shapes, &[-1], &axis(0)).is_none(), "negative");
    assert!(writes(&shapes, &[2], &axis(0)).is_none(), "equal to size");
    assert!(
        writes(&shapes, &[0], &axis(1)).is_none(),
        "axis out of range"
    );
    assert!(
        writes(&[vec![2], vec![2], vec![1]], &[0, 0], &axis(0)).is_none(),
        "index larger than src"
    );
    assert!(
        writes(&[vec![2, 2], vec![3, 1], vec![3, 1]], &[0, 0, 0], &axis(1)).is_none(),
        "index larger than self off the axis"
    );
    // An index without elements is not compared with the other shapes at all.
    assert!(writes(&[vec![2, 2], vec![0], vec![1]], &[], &axis(0)).is_some());
}

#[test]
fn exactness_labels_separate_copies_from_ordered_sums() {
    let rows: [&[f32]; 3] = [&[1.0], &[0.0], &[2.0]];
    let shapes = [vec![1], vec![1], vec![1]];
    let kind = |family: &str| {
        forward(
            family,
            &widen(&rows),
            &shapes,
            &axis(0),
            &TypedInputs::default(),
        )
        .expect("defined")
        .exactness
    };
    assert_eq!(kind("scatter"), SELECT_EXACT);
    assert_eq!(kind("masked_scatter"), SELECT_EXACT);
    assert_eq!(kind("scatter_add"), ASCENDING_F32);
}

fn forward_gate(
    family: &str,
    case: (&[&[f32]], &[Vec<usize>], &[u8]),
    candidate: &[f32],
) -> OracleStatus {
    let (rows, shapes, attributes) = case;
    score_forward_typed(
        (family, &f32_inputs(rows), shapes, attributes),
        &TypedInputs::default(),
        (candidate, None),
    )
    .status()
}

#[test]
fn forward_gate_rejects_planted_scatter_faults() {
    let rows: [&[f32]; 3] = [&[1.0, 2.0, 3.0], &[1.0, 1.0, 0.0], &[10.0, 20.0, 30.0]];
    let shapes = [vec![3], vec![3], vec![3]];
    let case = (&rows[..], &shapes[..], &axis(0)[..]);
    assert_eq!(
        forward_gate("scatter", case, &[30.0, 20.0, 3.0]),
        OracleStatus::Pass
    );
    // First writer wins instead of the last.
    assert_eq!(
        forward_gate("scatter", case, &[30.0, 10.0, 3.0]),
        OracleStatus::Fail
    );
    // The target is not copied where nothing is written.
    assert_eq!(
        forward_gate("scatter", case, &[30.0, 20.0, 0.0]),
        OracleStatus::Fail
    );
    // Each addition ran in the wrong place.
    assert_eq!(
        forward_gate("scatter_add", case, &[31.0, 32.0, 3.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        forward_gate("scatter_add", case, &[30.0, 22.0, 3.0]),
        OracleStatus::Fail
    );
}

#[test]
fn forward_gate_requires_ascending_order_of_the_additions() {
    // Ascending: (0 + 1) + 1e8 = 1e8 (1 is below half an ulp), then - 1e8 = 0.
    // Descending: (0 - 1e8) + 1e8 = 0, then + 1 = 1. The two orders differ.
    let rows: [&[f32]; 3] = [&[0.0], &[0.0, 0.0, 0.0], &[1.0, 1.0e8, -1.0e8]];
    let shapes = [vec![1], vec![3], vec![3]];
    let case = (&rows[..], &shapes[..], &axis(0)[..]);
    assert_eq!(
        forward_gate("scatter_add", case, &[0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        forward_gate("scatter_add", case, &[1.0]),
        OracleStatus::Fail
    );
    // -0 + -0 stays -0 and -0 + 0 is +0.
    let zeros: [&[f32]; 3] = [&[-0.0, -0.0], &[0.0, 1.0], &[-0.0, 0.0]];
    let shapes = [vec![2], vec![2], vec![2]];
    let case = (&zeros[..], &shapes[..], &axis(0)[..]);
    assert_eq!(
        forward_gate("scatter_add", case, &[-0.0, 0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        forward_gate("scatter_add", case, &[0.0, 0.0]),
        OracleStatus::Fail
    );
}

#[test]
fn integer_targets_are_scored_by_their_exact_words() {
    let typed = TypedInputs {
        dtypes: vec!["i64", "i64", "i64"],
        exact_i64: vec![
            Some(vec![16_777_217, 5]),
            Some(vec![1]),
            Some(vec![i64::MAX]),
        ],
    };
    let rows = [vec![0.0f32; 2], vec![1.0], vec![0.0]];
    let shapes = [vec![2], vec![1], vec![1]];
    let score = |bytes: &[u8]| {
        score_forward_typed(
            ("scatter", &rows, &shapes, &axis(0)),
            &typed,
            (&[], Some(bytes)),
        )
        .status()
    };
    let words = |values: [i64; 2]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    assert_eq!(score(&words([16_777_217, i64::MAX])), OracleStatus::Pass);
    // 16_777_217 through f32 is 16_777_216: a lossy target copy is caught.
    assert_eq!(score(&words([16_777_216, i64::MAX])), OracleStatus::Fail);
}

fn grad_gate(
    family: &str,
    case: (&[&[f32]], &[Vec<usize>], &[u8]),
    seed: &[f32],
    candidate: (&[f32], &[f32]),
) -> OracleStatus {
    let (rows, shapes, attributes) = case;
    score_vjp_typed(
        (family, &f32_inputs(rows), shapes, attributes),
        &TypedInputs::default(),
        (
            seed,
            &[Some(candidate.0.to_vec()), None, Some(candidate.1.to_vec())],
            &[true, false, true],
        ),
    )
    .status()
}

#[test]
fn scatter_gradient_gate_requires_the_last_writer_only() {
    // Slot 1 is written by sources 0 and 1 (source 1 wins), slot 0 by source 2.
    let rows: [&[f32]; 3] = [&[1.0, 2.0, 3.0], &[1.0, 1.0, 0.0], &[10.0, 20.0, 30.0]];
    let shapes = [vec![3], vec![3], vec![3]];
    let case = (&rows[..], &shapes[..], &axis(0)[..]);
    let seed = [1.5, 2.5, 4.0];
    // Base: zero where written; source: the winner gets the cotangent, the loser +0.
    assert_eq!(
        grad_gate("scatter", case, &seed, (&[0.0, 0.0, 4.0], &[0.0, 2.5, 1.5])),
        OracleStatus::Pass
    );
    // A plain gather to every duplicate (ATen's rule) is wrong.
    assert_eq!(
        grad_gate("scatter", case, &seed, (&[0.0, 0.0, 4.0], &[2.5, 2.5, 1.5])),
        OracleStatus::Fail
    );
    // The first writer is the one credited.
    assert_eq!(
        grad_gate("scatter", case, &seed, (&[0.0, 0.0, 4.0], &[2.5, 0.0, 1.5])),
        OracleStatus::Fail
    );
    // An overwritten base slot keeps its cotangent.
    assert_eq!(
        grad_gate("scatter", case, &seed, (&[0.0, 2.5, 4.0], &[0.0, 2.5, 1.5])),
        OracleStatus::Fail
    );
    // scatter_add credits every writer and passes the base through.
    assert_eq!(
        grad_gate("scatter_add", case, &seed, (&seed, &[2.5, 2.5, 1.5])),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("scatter_add", case, &seed, (&seed, &[0.0, 2.5, 1.5])),
        OracleStatus::Fail
    );
}

#[test]
fn copied_cotangents_keep_the_sign_of_zero() {
    let rows: [&[f32]; 3] = [&[1.0, 2.0], &[1.0], &[5.0]];
    let shapes = [vec![2], vec![1], vec![1]];
    let case = (&rows[..], &shapes[..], &axis(0)[..]);
    assert_eq!(
        grad_gate("scatter", case, &[-0.0, -0.0], (&[-0.0, 0.0], &[-0.0])),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("scatter", case, &[-0.0, -0.0], (&[0.0, 0.0], &[-0.0])),
        OracleStatus::Fail
    );
    assert_eq!(
        grad_gate("scatter", case, &[-0.0, -0.0], (&[-0.0, 0.0], &[0.0])),
        OracleStatus::Fail
    );
}

#[test]
fn masked_scatter_gradient_packs_the_selected_cotangents() {
    let rows: [&[f32]; 3] = [
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 0.0, 1.0, 1.0],
        &[9.0, 8.0, 7.0, 6.0, 5.0],
    ];
    let shapes = [vec![4], vec![4], vec![5]];
    let case = (&rows[..], &shapes[..], &[][..]);
    let seed = [0.5, 1.5, 2.5, 3.5];
    // Target: zero at the true positions. Source: seeds of true positions in order, zero tail.
    assert_eq!(
        grad_gate(
            "masked_scatter",
            case,
            &seed,
            (&[0.0, 1.5, 0.0, 0.0], &[0.5, 2.5, 3.5, 0.0, 0.0])
        ),
        OracleStatus::Pass
    );
    // The selected cotangents out of order.
    assert_eq!(
        grad_gate(
            "masked_scatter",
            case,
            &seed,
            (&[0.0, 1.5, 0.0, 0.0], &[3.5, 2.5, 0.5, 0.0, 0.0])
        ),
        OracleStatus::Fail
    );
    // The consumed prefix is not shifted by the unselected position.
    assert_eq!(
        grad_gate(
            "masked_scatter",
            case,
            &seed,
            (&[0.0, 1.5, 0.0, 0.0], &[0.5, 1.5, 2.5, 3.5, 0.0])
        ),
        OracleStatus::Fail
    );
    let gradient = vjp(
        "masked_scatter",
        &widen(&rows),
        &shapes,
        &seed.map(f64::from),
        (&[], &TypedInputs::default()),
    )
    .expect("defined");
    assert_eq!(gradient[1], Vec::<f64>::new(), "the mask has no gradient");
}
