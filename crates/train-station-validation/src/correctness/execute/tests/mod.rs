pub(super) mod construction_linspace;
pub(super) mod construction_normal;
pub(super) mod construction_randint_tests;
pub(super) mod construction_randperm_tests;
pub(super) mod construction_typed;
pub(super) mod construction_uniform;
#[cfg(feature = "libtorch-reference")]
pub(super) mod empty_extents_native;

use super::gradient_state::compare_state;
use crate::correctness::derivatives::encoded_f32;
use crate::correctness::execute::generic::vjp_rows;
use crate::correctness::{CheckKind, CheckStatus, ComparisonPolicy, compare_grads, f32_bytes};
use crate::worker::{GradSlot, IsolatedWorker};

use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(values: &[f32], exponent: Option<f32>, tracked: bool) -> Fixture {
    let mut bases = Vec::new();
    let mut inputs = Vec::new();
    for (name, data) in std::iter::once(("input", values.to_vec()))
        .chain(exponent.map(|value| ("exponent", vec![value; values.len()])))
    {
        bases.push(StorageBase::new(name, vec![data.len()], f32_bytes(&data)));
        inputs.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape: vec![data.len()],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: tracked.then(|| format!("leaf-{name}")),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }
    Fixture::new(bases, inputs)
}

#[test]
fn numeric_failures_do_not_fail_gradient_presence_or_shape() {
    let fixture = fixture(&[1.0, 2.0], None, true);
    let left = [GradSlot::Defined(encoded_f32(vec![2], &[9.0, f32::NAN]))];
    let right = [GradSlot::Defined(encoded_f32(vec![2], &[1.0, 2.0]))];

    assert_eq!(
        compare_grads(&left, &right, ComparisonPolicy::F32_IEEE).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare_state(&fixture, &left, &right).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_state(&fixture, &[GradSlot::Unused], &[GradSlot::Unused]).status(),
        CheckStatus::Pass
    );
}

#[test]
fn state_rejects_arity_unrequested_defined_unused_zero_and_storage_shape() {
    let tracked = fixture(&[1.0, 2.0], None, true);
    let untracked = fixture(&[1.0, 2.0], None, false);
    let zero = [GradSlot::Defined(encoded_f32(vec![2], &[0.0, 0.0]))];

    assert_eq!(
        compare_state(&tracked, &zero, &[]).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare_state(&untracked, &zero, &zero).status(),
        CheckStatus::Fail
    );

    for (left, right) in [
        (&zero[..], &[GradSlot::Unused][..]),
        (&[GradSlot::Unused][..], &zero[..]),
    ] {
        assert_eq!(
            compare_state(&tracked, left, right).status(),
            CheckStatus::Fail
        );
    }

    let wrong_shape = [GradSlot::Defined(encoded_f32(vec![1, 2], &[0.0, 0.0]))];
    assert_eq!(
        compare_state(&tracked, &wrong_shape, &wrong_shape).status(),
        CheckStatus::Fail
    );

    let wrong_length = [GradSlot::Defined(encoded_f32(vec![2], &[0.0]))];
    assert_eq!(
        compare_state(&tracked, &wrong_length, &wrong_length).status(),
        CheckStatus::Fail
    );
}

#[test]
fn view_gradient_state_uses_storage_leaf_shape_instead_of_logical_view_shape() {
    let fixture = Fixture::new(
        vec![StorageBase::new(
            "input",
            vec![3],
            f32_bytes(&[1.0, 2.0, 3.0]),
        )],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: vec![2],
                byte_strides: vec![4],
                byte_offset: 4,
            },
            TensorIdentity {
                base_id: "input".to_string(),
                leaf_id: Some("leaf-input".to_string()),
                view_recipe: ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: 3,
                },
            },
        )],
    );
    fixture.encode().unwrap();

    let storage = [GradSlot::Defined(encoded_f32(vec![3], &[0.0, 1.0, 1.0]))];
    let logical = [GradSlot::Defined(encoded_f32(vec![2], &[1.0, 1.0]))];
    assert_eq!(
        compare_state(&fixture, &storage, &storage).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_state(&fixture, &logical, &logical).status(),
        CheckStatus::Fail
    );
}

#[test]
#[ignore = "requires explicit immutable candidate/reference cohort; executes real VJP/report paths"]
fn pow_ieee_actual_vjp_rows_and_report_emission() {
    use crate::correctness::report::{ReportProvenance, ReportWriter, ResultWrite};
    use crate::worker::{BackendKind, WorkerConfiguration, WorkerRole, WorkerSettings};

    let root = std::path::PathBuf::from(std::env::var("TS_VALIDATION_PHASE_A_COHORT").unwrap());

    let spawn = |role, name| {
        let mut worker = IsolatedWorker::spawn(
            &root.join(name),
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap(),
        )
        .unwrap();
        worker.handshake(role).unwrap();
        worker
    };

    let mut candidate = spawn(WorkerRole::Candidate, "train-station-candidate");
    let mut reference = Some(spawn(WorkerRole::Reference, "train-station-reference"));

    let mut writer = ReportWriter::create(
        root.join("pow-ieee-report"),
        "phase-a-pow-ieee".to_string(),
        ReportProvenance {
            profile_id: "cpu-f32-strict".to_string(),
            candidate: root.join("train-station-candidate"),
            reference: Some(root.join("train-station-reference")),
            oracle_complete: true,
        },
    )
    .unwrap();

    writer.write_manifest().unwrap();
    for family in ["pow", "pow_scalar"] {
        let mut case = crate::correctness::cases::seed_cases_for(family, false)
            .unwrap()
            .into_iter()
            .find(|case| !case.gap && case.seed.is_some())
            .unwrap();
        for (label, base, exponent, seed) in [
            (
                "matching-classes",
                2.0,
                2.0,
                vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
            ),
            ("raw-native-numeric-failure", -1.0, 33554432.0, vec![1.0]),
        ] {
            case.case_id = format!("phase-a-{family}-{label}");
            case.scenario = label.to_string();
            case.fixture = fixture(
                &vec![base; seed.len()],
                (family == "pow").then_some(exponent),
                true,
            );
            case.attributes = if family == "pow_scalar" {
                exponent.to_le_bytes().to_vec()
            } else {
                Vec::new()
            };
            case.force_path = None;
            case.checks = vec![CheckKind::Vjp, CheckKind::GradientState];
            case.seed = Some(seed.clone());

            writer.write_case(&case).unwrap();
            let outputs = [encoded_f32(vec![seed.len() as u64], &vec![1.0; seed.len()])];
            let rows = vjp_rows(
                (&mut candidate, &mut reference),
                (&case, None),
                (case.fixture.encode().unwrap(), &seed, &outputs),
            )
            .unwrap();

            assert_eq!(rows[1].status, CheckStatus::Pass);
            if label == "matching-classes" {
                assert_eq!(rows[0].status, CheckStatus::Pass);
            }
            if label == "raw-native-numeric-failure" && family == "pow" {
                assert_eq!(rows[0].status, CheckStatus::Fail);
            }

            for row in rows {
                writer
                    .write_result(ResultWrite {
                        case_id: &case.case_id,
                        check_id: &format!("{}-{}", case.case_id, row.kind.as_str()),
                        kind: row.kind,
                        status: row.status,
                        reason: row.reason.as_deref(),
                        comparison: row.comparison.as_ref(),
                        paths: &row.paths,
                        policy: crate::correctness::compare::vjp_policy(family),
                        evidence: &row.evidence,
                        certified: None,
                        accuracy: None,
                    })
                    .unwrap();
            }
        }
    }
}

mod certificate_report;
