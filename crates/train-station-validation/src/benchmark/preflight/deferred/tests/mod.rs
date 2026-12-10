use train_station::CpuThreading;

use super::{linear_request, request, resolve};
use crate::benchmark::preflight::census::Census;
use crate::benchmark::preflight::frozen::LIMITS;
use crate::worker::stages::StageSet;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

#[test]
fn deferred_baselines_preserve_exact_shapes_both_leaf_demands_and_nonunit_seeds() {
    for (geometry, operation, left, right) in [
        ("matmul-broadcast", "matmul", vec![4, 17, 33], vec![33, 19]),
        ("linear-weight", "linear", vec![4, 17, 33], vec![19, 33]),
        ("bmm-control", "bmm", vec![4, 17, 33], vec![4, 33, 19]),
        ("nonbroadcast-control", "matmul", vec![17, 33], vec![33, 19]),
        (
            "same-total-rows-control",
            "matmul",
            vec![68, 33],
            vec![33, 19],
        ),
    ] {
        for dtype in ["f32", "f64"] {
            for scope in [TimingScope::BackwardOnly, TimingScope::ForwardBackward] {
                let request =
                    request(geometry, dtype, (scope, (CpuThreading::CallerOnly, 1))).unwrap();

                let expected = if dtype == "f64" {
                    format!("{operation}_f64")
                } else {
                    operation.into()
                };

                assert_eq!(request.operation_name(), expected);
                assert!(request.force_path().is_none());
                let ticket = request.timing().unwrap();
                assert_eq!(ticket.tracking(), 3);
                let stages = StageSet::decode(request.fixture(), ticket, LIMITS).unwrap();
                stages.validate_request(&request).unwrap();

                let stage = &stages.stages()[0];
                assert_eq!(stage.inputs().tensors()[0].shape(), left);
                assert_eq!(stage.inputs().tensors()[1].shape(), right);
                assert!(
                    stage
                        .inputs()
                        .tensors()
                        .iter()
                        .all(|tensor| tensor.leaf_id().is_some())
                );
                assert_eq!(stage.inputs().bases()[0].dtype(), dtype);
                let seed = stage.seed().unwrap();
                assert_eq!(seed.bases()[0].dtype(), dtype);
                assert_eq!(seed.tensors()[0].shape().last(), Some(&19));

                let bytes = seed.bases()[0].bytes();
                if dtype == "f64" {
                    assert_eq!(&bytes[..8], &(-0.375f64).to_le_bytes());
                    assert_eq!(&bytes[8..16], &(-0.25f64).to_le_bytes());
                } else {
                    assert_eq!(&bytes[..4], &(-0.375f32).to_le_bytes());
                    assert_eq!(&bytes[4..8], &(-0.25f32).to_le_bytes());
                }
            }
        }
    }
}

#[test]
fn linear_dw_controls_preserve_the_frozen_batch_sizes_bias_and_all_leaf_demand() {
    for rows in [1, 64] {
        for dtype in ["f32", "f64"] {
            for scope in [TimingScope::BackwardOnly, TimingScope::ForwardBackward] {
                let request =
                    linear_request(rows, dtype, (scope, (CpuThreading::CallerOnly, 1))).unwrap();

                let ticket = request.timing().unwrap();
                let stages = StageSet::decode(request.fixture(), ticket, LIMITS).unwrap();
                stages.validate_request(&request).unwrap();

                assert_eq!(ticket.tracking(), 7);
                let tensors = stages.stages()[0].inputs().tensors();
                assert_eq!(tensors[0].shape(), [rows, 784]);
                assert_eq!(tensors[1].shape(), [128, 784]);
                assert_eq!(tensors[2].shape(), [128]);
                assert!(tensors.iter().all(|tensor| tensor.leaf_id().is_some()));
                assert_eq!(
                    stages.stages()[0].seed().unwrap().tensors()[0].shape(),
                    [rows, 128]
                );
                assert!(request.case_id().contains("-control-"));
            }
        }
    }
}

#[test]
fn deferred_census_binds_sixty_order_controls_and_only_canonical_family_scopes() {
    let mut census = Census::default();

    for (name, scope, origin) in [
        ("warm", TimingScope::ForwardWarm, "panel-f64-grid"),
        ("backward", TimingScope::BackwardOnly, "family-sqrt"),
        ("cold", TimingScope::ForwardCold, "panel-f64-grid"),
        ("experiment", TimingScope::ForwardWarm, "trial-epilogue"),
    ] {
        let request = CaseRequest::new(name, ("add", "1.0.0"), (vec![], vec![]))
            .with_timing(TimingTicket::new(scope, 1, 1));
        census.insert(&request, origin).unwrap();
    }

    resolve(&mut census).unwrap();
    assert_eq!(census.rows.len(), 136);
    assert_eq!(
        census
            .rows
            .values()
            .filter(|row| row.force.is_empty())
            .count(),
        88
    );
    assert_eq!(
        census
            .rows
            .values()
            .filter(|row| row.aliases.contains("deferred-contraction"))
            .count(),
        60
    );

    let typed: Vec<_> = census
        .rows
        .values()
        .filter(|row| row.aliases.contains("deferred-S17.89"))
        .map(|row| row.case_id.as_str())
        .collect();

    assert_eq!(typed, ["backward", "warm"]);
    assert!(census.rows.values().all(|row| !row.completed));
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn deferred_three_roles_complete_canonical_projection_baselines_and_strictly_replay() {
    let mut requests = Vec::new();

    for geometry in [
        "matmul-broadcast",
        "linear-weight",
        "bmm-control",
        "nonbroadcast-control",
        "same-total-rows-control",
    ] {
        for dtype in ["f32", "f64"] {
            for scope in [TimingScope::BackwardOnly, TimingScope::ForwardBackward] {
                requests.push(
                    request(geometry, dtype, (scope, (CpuThreading::CallerOnly, 1))).unwrap(),
                );
            }
        }
    }

    crate::benchmark::preflight::tests::lifecycle_tests::run(&requests, "arm-deferred");
}
