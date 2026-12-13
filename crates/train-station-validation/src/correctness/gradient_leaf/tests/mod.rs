use super::shared_leaf_gradient_row;
use crate::correctness::CheckStatus;
use crate::worker::{EncodedTensor, GradSlot};

fn defined(shape: &[usize], values: &[f32]) -> GradSlot {
    let shape = shape.iter().copied().map(|dim| dim as u64).collect();
    GradSlot::Defined(EncodedTensor::new(
        shape,
        crate::correctness::f32_bytes(values),
    ))
}

fn diamond_row(published: &[f32]) -> crate::correctness::execute::CheckRow {
    let fixture = crate::correctness::seed_graphs::diamond_pair(&[1.0, -2.0]).expect("diamond");
    let inputs = vec![vec![1.0f32, -2.0], vec![1.0, -2.0]];
    let shapes = vec![vec![2usize], vec![2]];
    let seed = [0.5f32, -1.0];
    let grads = vec![defined(&[2], published), defined(&[2], published)];

    shared_leaf_gradient_row("add", (&fixture, &inputs, &shapes), (&[], &seed, &grads))
}

#[test]
fn unaccumulated_diamond_partial_fails_and_twice_seed_passes() {
    let planted = diamond_row(&[0.5, -1.0]);
    assert_eq!(planted.status, CheckStatus::Fail);
    let planted_score = planted.accuracy.expect("scored the unaccumulated partial");
    assert!(planted_score.max_ulp().unwrap_or(0) > 2);
    assert_eq!(planted_score.ulp_histogram().expect("ulp").total(), 2);

    let row = diamond_row(&[1.0, -2.0]);
    assert_eq!(row.status, CheckStatus::Pass);
    let score = row.accuracy.expect("scored");
    assert_eq!(score.max_ulp(), Some(0));
    assert_eq!(score.ulp_histogram().expect("ulp").exact, 2);
}

#[test]
fn transpose_leaf_scatters_with_view_strides() {
    let fixture = crate::correctness::seed_graphs::transpose_add_pair().expect("transpose");
    let inputs = vec![vec![1.0f32, 2.0, 3.0, 4.0], vec![1.0, 3.0, 2.0, 4.0]];
    let shapes = vec![vec![2usize, 2], vec![2, 2]];
    let seed = [1.0f32, 2.0, 3.0, 4.0];
    let accumulated = [2.0f32, 5.0, 5.0, 8.0];
    let grads = vec![
        defined(&[2, 2], &accumulated),
        defined(&[2, 2], &accumulated),
    ];
    let row = shared_leaf_gradient_row("add", (&fixture, &inputs, &shapes), (&[], &seed, &grads));
    assert_eq!(row.status, CheckStatus::Pass);
    let score = row.accuracy.expect("scored");
    assert_eq!(score.max_ulp(), Some(0));
    assert_eq!(score.ulp_histogram().expect("ulp").exact, 4);

    let identity = [2.0f32, 4.0, 6.0, 8.0];
    let grads = vec![defined(&[2, 2], &identity), defined(&[2, 2], &identity)];
    let missed =
        shared_leaf_gradient_row("add", (&fixture, &inputs, &shapes), (&[], &seed, &grads));
    assert_eq!(missed.status, CheckStatus::Fail);
}

#[test]
fn disagreeing_storage_publications_fail() {
    let fixture = crate::correctness::seed_graphs::diamond_pair(&[1.0, -2.0]).expect("diamond");
    let inputs = vec![vec![1.0f32, -2.0], vec![1.0, -2.0]];
    let shapes = vec![vec![2usize], vec![2]];
    let seed = [0.5f32, -1.0];
    let grads = vec![defined(&[2], &[1.0, -2.0]), defined(&[2], &[0.5, -1.0])];
    let row = shared_leaf_gradient_row("add", (&fixture, &inputs, &shapes), (&[], &seed, &grads));
    assert_eq!(row.status, CheckStatus::Fail);
    assert!(row.accuracy.is_none());
    assert!(
        row.reason
            .as_deref()
            .unwrap_or("")
            .contains("different gradients")
    );
}
