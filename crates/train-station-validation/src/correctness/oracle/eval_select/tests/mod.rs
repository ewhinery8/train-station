//! Hand-derived selection cases and planted faults through the real scoring gates.
//!
//! Expectations are written out from the definitions, not computed by the kernels.

use super::{SELECT_EXACT, TypedInputs, forward, gather_map, vjp};
use crate::correctness::oracle::{OracleStatus, ScoreKind, score_forward_typed, score_vjp_typed};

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
fn gather_follows_the_definition_on_each_axis() {
    // self = [[1, 2], [3, 4]], index = [[0, 1], [1, 0]].
    let rows: [&[f32]; 2] = [&[1.0, 2.0, 3.0, 4.0], &[0.0, 1.0, 1.0, 0.0]];
    let shapes = [vec![2, 2], vec![2, 2]];
    // dim 0: out[i][j] = self[index[i][j]][j].
    assert_eq!(
        values("gather", &rows, &shapes, &axis(0)),
        [1.0, 4.0, 3.0, 2.0]
    );
    // dim 1: out[i][j] = self[i][index[i][j]].
    assert_eq!(
        values("gather", &rows, &shapes, &axis(1)),
        [1.0, 2.0, 4.0, 3.0]
    );
    assert_eq!(
        values("gather", &rows, &shapes, &axis(-1)),
        [1.0, 2.0, 4.0, 3.0]
    );
}

#[test]
fn gather_rejects_what_the_operation_rejects() {
    let shapes = [vec![2], vec![1]];
    let index = [-1i64];
    assert!(gather_map(&shapes, &index, &axis(0)).is_none(), "negative");
    assert!(
        gather_map(&shapes, &[2], &axis(0)).is_none(),
        "equal to size"
    );
    assert!(
        gather_map(&shapes, &[0], &axis(1)).is_none(),
        "axis out of range"
    );
    assert!(
        gather_map(&[vec![2, 2], vec![3, 1]], &[0, 0, 0], &axis(1)).is_none(),
        "index larger than self off the axis"
    );
    // An index without elements is not compared with the source at all.
    assert!(gather_map(&[vec![2, 2], vec![0]], &[], &axis(0)).is_some());
}

#[test]
fn exact_integers_name_slots_that_f32_cannot() {
    let shapes = [vec![16_777_233], vec![2]];
    let exact = gather_map(&shapes, &[16_777_217, 16_777_219], &axis(0)).expect("in range");
    assert_eq!(exact.source, [16_777_217, 16_777_219]);
    // The same two indices through f32 land on neighbours.
    let logical = [16_777_217.0f32, 16_777_219.0];
    let typed = TypedInputs::default();
    let widened: Vec<i64> = typed.integers(1, &[f64::from(logical[0]), f64::from(logical[1])]);
    assert_eq!(widened, [16_777_216, 16_777_220]);
    let carried = TypedInputs {
        dtypes: vec!["f32", "i64"],
        exact_i64: vec![None, Some(vec![16_777_217, 16_777_219])],
    };
    assert_eq!(carried.integers(1, &[f64::NAN]), [16_777_217, 16_777_219]);
}

#[test]
fn index_select_repeats_and_reorders_slices() {
    let rows: [&[f32]; 2] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2.0, 0.0, 2.0]];
    let shapes = [vec![2, 3], vec![3]];
    assert_eq!(
        values("index_select", &rows, &shapes, &axis(1)),
        [3.0, 1.0, 3.0, 6.0, 4.0, 6.0]
    );
    // A scalar source needs one index and stays a scalar.
    let scalar: [&[f32]; 2] = [&[7.0], &[0.0]];
    let oracle = forward(
        "index_select",
        &widen(&scalar),
        &[vec![], vec![1]],
        &axis(0),
        &TypedInputs::default(),
    )
    .expect("scalar");
    assert_eq!(oracle.values, [7.0]);
    let two_indices: [&[f32]; 2] = [&[7.0], &[0.0, 0.0]];
    assert!(
        forward(
            "index_select",
            &widen(&two_indices),
            &[vec![], vec![2]],
            &axis(0),
            &TypedInputs::default()
        )
        .is_none()
    );
}

#[test]
fn masked_select_lists_true_positions_of_the_common_shape() {
    // self [2, 1] against mask [1, 3]: the common shape is [2, 3].
    let rows: [&[f32]; 2] = [&[10.0, 20.0], &[1.0, 0.0, 1.0]];
    let shapes = [vec![2, 1], vec![1, 3]];
    assert_eq!(
        values("masked_select", &rows, &shapes, &[]),
        [10.0, 10.0, 20.0, 20.0]
    );
    // The gradient of a broadcast self sums over the repeats it fed.
    let grads = vjp(
        "masked_select",
        &widen(&rows),
        &shapes,
        &[1.0, 2.0, 3.0, 4.0],
        (&[], &TypedInputs::default()),
    )
    .expect("vjp");
    assert_eq!(grads, [vec![3.0, 7.0], vec![]]);
}

#[test]
fn masked_select_gradient_scatters_into_zeros() {
    let rows: [&[f32]; 2] = [&[1.0, 2.0, 3.0, 4.0], &[0.0, 1.0, 0.0, 1.0]];
    let shapes = [vec![4], vec![4]];
    let grads = vjp(
        "masked_select",
        &widen(&rows),
        &shapes,
        &[5.0, 6.0],
        (&[], &TypedInputs::default()),
    )
    .expect("vjp");
    assert_eq!(grads[0], [0.0, 5.0, 0.0, 6.0]);
    // Nothing selected: an empty output and a zero gradient.
    let none: [&[f32]; 2] = [&[1.0, 2.0], &[0.0, 0.0]];
    let empty = vjp(
        "masked_select",
        &widen(&none),
        &[vec![2], vec![2]],
        &[],
        (&[], &TypedInputs::default()),
    )
    .expect("vjp");
    assert_eq!(empty[0], [0.0, 0.0]);
}

#[test]
fn masked_fill_keeps_unmasked_and_zeroes_masked_gradient() {
    let rows: [&[f32]; 2] = [&[1.0, 2.0, 3.0], &[1.0, 0.0, 1.0]];
    let shapes = [vec![3], vec![3]];
    let attributes = 9.5f32.to_le_bytes();
    assert_eq!(
        values("masked_fill", &rows, &shapes, &attributes),
        [9.5, 2.0, 9.5]
    );
    let grads = vjp(
        "masked_fill",
        &widen(&rows),
        &shapes,
        &[1.0, 2.0, 3.0],
        (&attributes, &TypedInputs::default()),
    )
    .expect("vjp");
    assert_eq!(grads[0], [0.0, 2.0, 0.0]);
    // A mask larger than the target is not a fill.
    assert!(
        forward(
            "masked_fill",
            &widen(&[&[1.0], &[1.0, 0.0]]),
            &[vec![1], vec![2]],
            &attributes,
            &TypedInputs::default()
        )
        .is_none()
    );
}

fn f32_gate(
    family: &str,
    rows: &[&[f32]],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    candidate: &[f32],
) -> OracleStatus {
    score_forward_typed(
        (family, &f32_inputs(rows), shapes, attributes),
        &TypedInputs::default(),
        (candidate, None),
    )
    .status()
}

/// The faults below go through [`score_forward_typed`], the function the ledger
/// calls, so the verdict is the gate's, not the test's.
#[test]
fn forward_gate_rejects_planted_selection_faults() {
    let rows: [&[f32]; 2] = [&[1.0, -0.0, f32::NAN, f32::INFINITY], &[3.0, 1.0, 2.0, 0.0]];
    let shapes = [vec![4], vec![4]];
    let truth = [f32::INFINITY, -0.0, f32::NAN, 1.0];
    let gate = |candidate: &[f32]| f32_gate("gather", &rows, &shapes, &axis(0), candidate);
    assert_eq!(gate(&truth), OracleStatus::Pass);
    // Dropped sign of zero.
    assert_eq!(
        gate(&[f32::INFINITY, 0.0, f32::NAN, 1.0]),
        OracleStatus::Fail
    );
    // NaN replaced by a number, and a number replaced by NaN.
    assert_eq!(gate(&[f32::INFINITY, -0.0, 0.0, 1.0]), OracleStatus::Fail);
    assert_eq!(gate(&[f32::NAN, -0.0, f32::NAN, 1.0]), OracleStatus::Fail);
    // Copies are exact: one ULP is a fault here, unlike the arithmetic families.
    let off = f32::from_bits(1.0f32.to_bits() + 1);
    assert_eq!(
        gate(&[f32::INFINITY, -0.0, f32::NAN, off]),
        OracleStatus::Fail
    );
    // Wrong length.
    assert_eq!(gate(&truth[..3]), OracleStatus::Fail);
}

#[test]
fn forward_gate_scores_typed_sources_by_bytes() {
    let typed = TypedInputs {
        dtypes: vec!["i64", "i64"],
        exact_i64: vec![Some(vec![5, -7, i64::MAX]), Some(vec![2, 0])],
    };
    let rows = [vec![5.0f32, -7.0, 0.0], vec![2.0, 0.0]];
    let shapes = [vec![3], vec![2]];
    let bytes = |words: &[i64]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let gate = |words: &[i64]| {
        score_forward_typed(
            ("index_select", &rows, &shapes, &axis(0)),
            &typed,
            (&[], Some(&bytes(words))),
        )
    };
    let pass = gate(&[i64::MAX, 5]);
    assert_eq!(pass.status(), OracleStatus::Pass);
    assert_eq!(pass.score_kind(), ScoreKind::ExactClass);
    // The i64 that f32 cannot hold must come through bit-exact.
    assert_eq!(gate(&[i64::MAX - 1, 5]).status(), OracleStatus::Fail);
    assert_eq!(gate(&[5, i64::MAX]).status(), OracleStatus::Fail);

    let bool_typed = TypedInputs {
        dtypes: vec!["bool", "bool"],
        exact_i64: vec![None, None],
    };
    let bools = [vec![1.0f32, 0.0, 1.0], vec![1.0, 0.0, 1.0]];
    let score = |out: &[u8]| {
        score_forward_typed(
            ("masked_select", &bools, &[vec![3], vec![3]], &[]),
            &bool_typed,
            (&[], Some(out)),
        )
        .status()
    };
    assert_eq!(score(&[1, 1]), OracleStatus::Pass);
    assert_eq!(score(&[1, 0]), OracleStatus::Fail);
}

#[test]
fn exactness_label_marks_copies() {
    let oracle = forward(
        "gather",
        &widen(&[&[1.0], &[0.0]]),
        &[vec![1], vec![1]],
        &axis(0),
        &TypedInputs::default(),
    )
    .expect("gather");
    assert_eq!(oracle.exactness, SELECT_EXACT);
}

fn grad_gate(
    family: &str,
    case: (&[&[f32]], &[Vec<usize>], &[u8]),
    seed: &[f32],
    candidate: &[f32],
) -> OracleStatus {
    let (rows, shapes, attributes) = case;
    score_vjp_typed(
        (family, &f32_inputs(rows), shapes, attributes),
        &TypedInputs::default(),
        (seed, &[Some(candidate.to_vec()), None], &[true, false]),
    )
    .status()
}

#[test]
fn gradient_gate_rejects_planted_selection_faults() {
    // index [0, 0, 1] into 3 sources: slot 0 sums the first two cotangents.
    let rows: [&[f32]; 2] = [&[1.0, 2.0, 3.0], &[0.0, 0.0, 1.0]];
    let shapes = [vec![3], vec![3]];
    let case = (&rows[..], &shapes[..], &axis(0)[..]);
    let seed = [1.5, 2.5, 4.0];
    let gate = |candidate: &[f32]| grad_gate("gather", case, &seed, candidate);
    assert_eq!(gate(&[4.0, 4.0, 0.0]), OracleStatus::Pass);
    // Overwrite instead of accumulate.
    assert_eq!(gate(&[2.5, 4.0, 0.0]), OracleStatus::Fail);
    // Gradient written into the wrong slot.
    assert_eq!(gate(&[4.0, 0.0, 4.0]), OracleStatus::Fail);
    // A lone -0 seed reaches the sum as +0 (ATen scatter_add).
    let lone = grad_gate("gather", case, &[-0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
    assert_eq!(lone, OracleStatus::Pass);
    let kept = grad_gate("gather", case, &[-0.0, 0.0, 0.0], &[-0.0, 0.0, 0.0]);
    assert_eq!(kept, OracleStatus::Fail);
    // A NaN cotangent must arrive as NaN, an infinite one as the same infinity.
    let nan_seed = [f32::NAN, 2.5, 4.0];
    assert_eq!(
        grad_gate("gather", case, &nan_seed, &[f32::NAN, 4.0, 0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("gather", case, &nan_seed, &[1.0, 4.0, 0.0]),
        OracleStatus::Fail
    );
    let inf_seed = [f32::INFINITY, 2.5, 4.0];
    assert_eq!(
        grad_gate("gather", case, &inf_seed, &[f32::INFINITY, 4.0, 0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("gather", case, &inf_seed, &[f32::NEG_INFINITY, 4.0, 0.0]),
        OracleStatus::Fail
    );
}

#[test]
fn copy_gradients_keep_the_sign_of_zero() {
    // masked_select of an unbroadcast source copies its cotangent: -0 stays -0.
    let rows: [&[f32]; 2] = [&[1.0, 2.0], &[1.0, 0.0]];
    let shapes = [vec![2], vec![2]];
    let case = (&rows[..], &shapes[..], &[][..]);
    assert_eq!(
        grad_gate("masked_select", case, &[-0.0], &[-0.0, 0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("masked_select", case, &[-0.0], &[0.0, 0.0]),
        OracleStatus::Fail
    );
    // masked_fill passes the cotangent through where the mask is false.
    let fill: [&[f32]; 2] = [&[1.0, 2.0], &[1.0, 0.0]];
    let value = 3.0f32.to_le_bytes();
    let case = (&fill[..], &shapes[..], &value[..]);
    assert_eq!(
        grad_gate("masked_fill", case, &[5.0, -0.0], &[0.0, -0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        grad_gate("masked_fill", case, &[5.0, -0.0], &[5.0, -0.0]),
        OracleStatus::Fail
    );
}
