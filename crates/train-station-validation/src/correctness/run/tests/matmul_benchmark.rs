use std::path::PathBuf;

use super::super::{
    CheckKind, MATMUL_BENCHMARK, ObservedCheck, Pass, matches_row, operations, reconcile, run_case,
    seed_cases_for, spawn, validation_ledger,
};
use crate::correctness::CheckStatus;
use crate::correctness::oracle::{OracleStatus, logical_f32, logical_shapes, score_forward};
use crate::worker::{WorkerRole, reference_provenance};

#[test]
fn matmul_benchmark_scope_requires_all_forward_checks_for_both_shapes() {
    let selected = operations("matmul_benchmark,matmul_benchmark").unwrap();
    assert_eq!(selected, [MATMUL_BENCHMARK]);
    assert!(!operations("seed").unwrap().contains(&MATMUL_BENCHMARK));
    assert_eq!(
        operations("matmul_benchmark,matmul").unwrap(),
        operations("matmul").unwrap()
    );

    let ledger = validation_ledger(&selected, Pass::All);
    let rows = ledger.rows();
    let cases = seed_cases_for(MATMUL_BENCHMARK, false).unwrap();
    let geometries = [[[512, 512], [512, 512]], [[4, 2048], [2048, 256]]];
    assert_eq!(cases.len(), geometries.len());
    assert_eq!(rows.len(), geometries.len());

    for ((case, row), shapes) in cases.iter().zip(rows).zip(geometries) {
        assert_eq!(case.contract.name(), "matmul");
        assert!(case.force_path.is_none() && case.seed.is_none());
        assert_eq!(case.fixture.tensors().len(), shapes.len());
        for ((input, base), shape) in case
            .fixture
            .tensors()
            .iter()
            .zip(case.fixture.bases())
            .zip(shapes)
        {
            assert_eq!(input.shape(), shape);
            assert_eq!(base.dtype(), "f32");
            assert_eq!(input.byte_strides(), [shape[1] as isize * 4, 4]);
            assert_eq!(input.byte_offset(), 0);
            assert!(input.leaf_id().is_none());
        }

        assert_eq!(row.checks(), case.checks);
        assert_eq!(case.obligation_ids, [row.id()]);
        let mut observed = Vec::new();
        for &kind in row.checks() {
            assert!(matches_row(row, case, kind));
            observed.push(ObservedCheck {
                kind,
                status: CheckStatus::Pass,
                allowance: None,
                certified: None,
            });
        }
        assert!(
            reconcile(&[row], std::slice::from_ref(&observed))
                .unwrap()
                .validated_supported_domain()
        );
        observed.retain(|check| check.kind != CheckKind::CanonicalInvariance);
        assert!(
            !reconcile(&[row], &[observed])
                .unwrap()
                .validated_supported_domain()
        );
    }
}

#[test]
fn matmul_benchmark_projection_oracle_rejects_a_corrupted_output() {
    let cases = seed_cases_for(MATMUL_BENCHMARK, false).unwrap();
    let projection = &cases[1];
    let inputs = projection.fixture.import().unwrap();
    let values = logical_f32(&inputs).unwrap();
    let shapes = logical_shapes(&inputs);
    let output = inputs[0].matmul(&inputs[1]).unwrap();
    assert_eq!(output.shape(), [4, 256]);

    let mut result = output.to_vec::<f32>().unwrap();
    let status =
        |observed: &[f32]| score_forward("matmul", &values, &shapes, &[], observed, None).status();
    assert_eq!(status(&result), OracleStatus::Pass);
    result[255] += 1.0;
    assert_eq!(status(&result), OracleStatus::Fail);
}

#[test]
#[ignore = "requires two external CPU workers and a pinned LibTorch provenance directory"]
#[allow(
    clippy::print_stderr,
    reason = "report the paths executed by external workers"
)]
fn matmul_benchmark_external_workers_pass_all_forward_checks() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let mut candidate = spawn(&path("TS_MATMUL_CANDIDATE"), WorkerRole::Candidate).unwrap();
    let reference = spawn(&path("TS_MATMUL_REFERENCE"), WorkerRole::Reference).unwrap();
    reference_provenance::verify_loaded(&reference, &path("TS_MATMUL_REFERENCE_PROVENANCE"))
        .unwrap();
    let mut reference = Some(reference);

    for case in seed_cases_for(MATMUL_BENCHMARK, false).unwrap() {
        let rows = run_case((&mut candidate, &mut reference), &case, (true, None)).unwrap();
        assert_eq!(rows.len(), case.checks.len());
        for (row, kind) in rows.iter().zip(case.checks) {
            assert_eq!(row.kind, kind);
            assert_eq!(
                row.status,
                CheckStatus::Pass,
                "{} {:?}",
                case.case_id,
                row.reason
            );
            if matches!(
                kind,
                CheckKind::ForwardValues | CheckKind::CanonicalInvariance
            ) {
                assert!(!row.paths.is_empty(), "{} {kind:?}", case.case_id);
            }
            eprintln!(
                "{} {kind:?}: {:?} bound_ratio={:?}",
                case.case_id,
                row.paths,
                row.accuracy
                    .as_ref()
                    .and_then(|report| report.bound_ratio_max())
            );
        }
    }
}
