use crate::correctness::oracle::{OracleStatus, evaluate_forward, evaluate_vjp, score_vjp};

const OMIT: i64 = i64::MIN;

fn words(values: &[i64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn line() -> Vec<Vec<f32>> {
    vec![vec![0.0, 1.0, 2.0, 3.0]]
}

#[test]
fn negative_step_and_broadcast_assignment_are_exact() {
    let reverse = words(&[1, 1, OMIT, OMIT, -1]);
    let values = evaluate_forward("index", &line(), &[vec![4]], &reverse).expect("reverse");
    assert_eq!(values.values, vec![3.0, 2.0, 1.0, 0.0]);

    let grads = evaluate_vjp(
        "index",
        &line(),
        &[vec![4]],
        &[1.0, 1.0],
        &words(&[1, 1, OMIT, OMIT, -2]),
    )
    .expect("step");
    assert_eq!(grads[0], vec![0.0, 1.0, 0.0, 1.0]);

    let assign = words(&[1, 1, 1, 4, 1]);
    let inputs = [vec![0.0, 1.0, 2.0, 3.0], vec![9.0]];
    let shapes = [vec![4], vec![1]];
    let values = evaluate_forward("set_index", &inputs, &shapes, &assign).expect("assign");
    assert_eq!(values.values, vec![0.0, 9.0, 9.0, 9.0]);
    let grads = evaluate_vjp("set_index", &inputs, &shapes, &[1.0; 4], &assign).expect("grad");
    assert_eq!(grads[0], vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(grads[1], vec![3.0]);
}

#[test]
fn nonuniform_seeds_land_at_their_positions() {
    // x[1:, ::-1] on [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    let specs = words(&[2, 1, 1, OMIT, 1, 1, OMIT, OMIT, -1]);
    let grid = vec![(0..9).map(|value| value as f32).collect::<Vec<_>>()];
    let shapes = [vec![3, 3]];
    let values = evaluate_forward("index", &grid, &shapes, &specs).expect("forward");
    assert_eq!(values.values, vec![5.0, 4.0, 3.0, 8.0, 7.0, 6.0]);

    let seed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let grads = evaluate_vjp("index", &grid, &shapes, &seed, &specs).expect("vjp");
    assert_eq!(grads[0], vec![0.0, 0.0, 0.0, 3.0, 2.0, 1.0, 6.0, 5.0, 4.0]);

    // A leading size-1 value axis sums into the same slots as the stripped value.
    let inputs = [grid[0].clone(), vec![0.0; 6]];
    let sets = [vec![3, 3], vec![1, 2, 3]];
    let seed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let grads = evaluate_vjp("set_index", &inputs, &sets, &seed, &specs).expect("assign");
    assert_eq!(grads[0], vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(grads[1], vec![6.0, 5.0, 4.0, 9.0, 8.0, 7.0]);
}

#[test]
fn a_huge_step_keeps_one_coordinate_and_bad_specs_are_rejected() {
    let one = words(&[1, 1, OMIT, OMIT, i64::MAX]);
    let values = evaluate_forward("index", &line(), &[vec![4]], &one).expect("huge step");
    assert_eq!(values.values, vec![0.0]);

    for bad in [
        words(&[1, 1, OMIT, OMIT, 0]),
        words(&[2, 2, 0, 0, 0, 2, 0, 0, 0]),
        words(&[1, 0, 4, 0, 0]),
        words(&[2, 0, 0, 0, 0, 0, 0, 0, 0]),
    ] {
        assert!(evaluate_forward("index", &line(), &[vec![4]], &bad).is_none());
    }
}

/// The real VJP gate separates `-0` from `+0` for the index family.
#[test]
fn the_vjp_gate_rejects_a_lost_negative_zero() {
    let specs = words(&[1, 1, 1, 3, 1]);
    let seed = [-0.0f32, -0.0];
    let kept = [0.0f32, -0.0, -0.0, 0.0];
    let lost = [0.0f32, 0.0, 0.0, 0.0];

    let score = |grad: &[f32]| {
        score_vjp(
            "index",
            &line(),
            &[vec![4]],
            &specs,
            &seed,
            &[Some(grad.to_vec())],
            &[true],
        )
        .status()
    };

    assert_eq!(score(&kept), OracleStatus::Pass);
    assert_eq!(score(&lost), OracleStatus::Fail);
}
