//! Native-only frozen observations and portable run-owned artifact mutation controls.

use std::path::Path;

use train_station::{BackwardOptions, Tensor};

use super::{
    CertificateAuthority, CheckKind, CheckStatus, NativeErrorAcceptance, PROOFS, ProjectionCase,
    SeedCase, ValidationError, compare_wide_grads, decode_grad_dump, field, value_policy,
};
use crate::correctness::artifacts::ArtifactBinder;
use crate::report::{JsonNumber, JsonObject, JsonValue, write_json};
use crate::worker::{
    CandidateCall, CandidateRegistry, CaseRequest, EncodedTensor, GradSlot, ProtocolLimits,
    RunKind, WorkerOutcome, probe_native_case,
};

fn observed(family: &str, scenario: &str) -> (SeedCase, Vec<u8>) {
    let case = crate::correctness::dtype_f64::family_cases(family)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == scenario && case.derivative_order == 1)
        .unwrap();
    let imported = case
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let registry = CandidateRegistry::seed().unwrap();
    let outputs = registry
        .invoke(CandidateCall {
            name: case.contract.name(),
            version: case.contract.semantic_version(),
            attributes: &case.attributes,
            inputs: &imported.inputs,
        })
        .unwrap();

    let values = case.seed_wide.as_ref().unwrap();
    let seed = Tensor::from_iter(values.iter().copied(), outputs[0].shape()).unwrap();
    let shape: Vec<_> = outputs[0]
        .shape()
        .iter()
        .map(|&extent| extent as u64)
        .collect();

    outputs[0]
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();

    let candidate: Vec<_> = imported
        .leaves
        .iter()
        .map(|leaf| {
            let gradient = leaf.as_ref().unwrap().grad().unwrap();
            GradSlot::Defined(EncodedTensor::new(
                gradient
                    .shape()
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect(),
                gradient
                    .to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ))
        })
        .collect();

    let request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode().unwrap()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    ));

    let WorkerOutcome::Checked {
        grads: reference, ..
    } = probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
    else {
        panic!("native VJP did not return gradients");
    };

    let mut raw = Vec::new();
    for (tag, group) in [(b'C', &candidate), (b'R', &reference)] {
        raw.push(tag);
        raw.extend_from_slice(&(group.len() as u32).to_le_bytes());
        for slot in group {
            let GradSlot::Defined(tensor) = slot else {
                panic!("requested gradient is unused")
            };
            raw.push(1);
            raw.extend_from_slice(&(tensor.bytes().len() as u32).to_le_bytes());
            raw.extend_from_slice(tensor.bytes());
        }
    }

    (case, raw)
}

#[test]
fn frozen_projection_conflicts_accept_only_the_original_inputs_and_complete_raw_pairs() {
    let authority = CertificateAuthority::for_tests();

    for family in ["bmm_f64", "linear_f64"] {
        let (case, raw) = observed(family, "large_team");
        let certificate = authority.classify_projection_case(&case, &raw).unwrap();
        assert!(certificate.projection.is_some());

        let mut fault = raw.clone();
        for index in [10, raw.len() / 2 + 10] {
            fault[index] ^= 1;
            assert!(authority.classify_projection_case(&case, &fault).is_none());
            fault[index] ^= 1;
        }

        let mut changed = case.clone();
        changed.seed_wide.as_mut().unwrap()[0] += 0.5;
        assert!(authority.classify_projection_case(&changed, &raw).is_none());
        changed = case.clone();
        changed.case_id.push_str("-bmm_cpu_scalar-1.0.0");
        assert!(authority.classify_projection_case(&changed, &raw).is_none());
        changed = case.clone();
        changed
            .checks
            .retain(|kind| *kind != CheckKind::GradientOracle);
        assert!(authority.classify_projection_case(&changed, &raw).is_none());
        changed = case.clone();
        changed
            .checks
            .retain(|kind| *kind != CheckKind::CanonicalInvariance);
        assert!(authority.classify_projection_case(&changed, &raw).is_none());

        let fixture = case.fixture.encode().unwrap();
        let seed: Vec<_> = case
            .seed_wide
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let original = ProjectionCase {
            id: &case.case_id,
            family,
            version: "1.0.0",
            fixture: &fixture,
            attributes: &[],
            seed: &seed,
        };

        let mut altered_fixture = fixture.clone();
        let last = altered_fixture.len() - 1;
        altered_fixture[last] ^= 1;

        for altered in [
            ProjectionCase {
                version: "1.0.1",
                ..original
            },
            ProjectionCase {
                attributes: &[1],
                ..original
            },
            ProjectionCase {
                fixture: &altered_fixture,
                ..original
            },
            ProjectionCase {
                id: "bmm_f64-matrix-1",
                ..original
            },
        ] {
            assert!(authority.classify_projection(altered, &raw).is_none());
        }

        let (neighbor, neighbor_raw) = observed(family, "matrix");
        assert!(
            authority
                .classify_projection_case(&neighbor, &neighbor_raw)
                .is_none()
        );
    }
}

fn replace(object: &JsonObject, key: &str, replacement: JsonValue) -> JsonObject {
    JsonObject::from_fields(
        object
            .fields()
            .iter()
            .map(|(name, value)| {
                (
                    name.clone(),
                    if name == key {
                        replacement.clone()
                    } else {
                        value.clone()
                    },
                )
            })
            .collect(),
    )
    .unwrap()
}

fn artifact(binder: &ArtifactBinder, value: &JsonValue) -> JsonValue {
    let mut bytes = Vec::new();
    write_json(value, &mut bytes).unwrap();

    binder
        .write(
            ("native-error-raw", "results/raw.native-error.json", "json"),
            &bytes,
        )
        .unwrap()
}

fn records(
    binder: &ArtifactBinder,
    case: &SeedCase,
    raw: &[u8],
) -> (JsonValue, JsonValue, JsonValue) {
    let fixture = binder
        .write(
            ("fixture", "cases/fixture.bin", "bin"),
            &case.fixture.encode().unwrap(),
        )
        .unwrap();
    let attributes = binder
        .write(("attributes", "cases/attributes.bin", "bin"), &[])
        .unwrap();
    let seed: Vec<_> = case
        .seed_wide
        .as_ref()
        .unwrap()
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let seed = binder
        .write(("seed", "cases/seed.bin", "bin"), &seed)
        .unwrap();
    let contract = binder
        .write(
            ("contract", "cases/contract.txt", "txt"),
            format!("{}@1.0.0\n", case.family).as_bytes(),
        )
        .unwrap();

    let inputs = JsonValue::Array(vec![
        fixture.clone(),
        attributes.clone(),
        seed.clone(),
        contract.clone(),
    ]);

    let original = JsonValue::pairs(&[
        ("case_id", JsonValue::String(case.case_id.clone())),
        ("operation", JsonValue::String(case.family.clone())),
        ("semantic_version", JsonValue::String("1.0.0".into())),
        ("scenario", JsonValue::String(case.scenario.clone())),
        (
            "derivative_order",
            JsonValue::Number(JsonNumber::integer(1).unwrap()),
        ),
        (
            "required_checks",
            JsonValue::Array(
                case.checks
                    .iter()
                    .map(|kind| JsonValue::String(kind.as_str().into()))
                    .collect(),
            ),
        ),
        ("fixture", fixture),
        ("attributes", attributes),
        ("seed_fixture", seed),
        ("contract", contract),
    ])
    .unwrap();

    let dump = binder
        .write(("raw", "results/raw.bin", "bin"), raw)
        .unwrap();
    let certificate = CertificateAuthority::for_tests()
        .classify_projection_case(case, raw)
        .unwrap();
    let sidecar = certificate.json(dump.clone(), inputs).unwrap();

    let (candidate, reference) = decode_grad_dump(raw, &case.fixture).unwrap();
    let comparison = compare_wide_grads(&candidate, &reference, |slot| {
        crate::correctness::execute::wide_gradient_policy(&case.family, &case.fixture, slot)
    });

    assert_eq!(comparison.status(), CheckStatus::Fail);

    let check = JsonValue::pairs(&[
        ("check_id", JsonValue::String("raw".into())),
        ("check_kind", JsonValue::String("vjp".into())),
        ("status", JsonValue::String("fail".into())),
        (
            "reason",
            JsonValue::String(comparison.reason().unwrap().into()),
        ),
        (
            "comparison",
            crate::correctness::report_json::comparison_json(
                Some(&comparison),
                value_policy(&case.family),
            )
            .unwrap(),
        ),
        (
            "evidence",
            JsonValue::Array(vec![dump, artifact(binder, &sidecar)]),
        ),
    ])
    .unwrap();

    (original, check, sidecar)
}

fn verify(
    root: &Path,
    case: &JsonObject,
    check: &JsonObject,
) -> Result<Option<NativeErrorAcceptance>, ValidationError> {
    super::super::evidence::verify_report_exception(root, case, check)
}

#[test]
fn projection_report_reverification_rejects_case_seed_raw_proof_and_sidecar_mutants() {
    for family in ["bmm_f64", "linear_f64"] {
        let root = std::env::temp_dir().join(format!(
            "projection-certificate-{}-{family}",
            std::process::id()
        ));

        let binder = ArtifactBinder::new(root.clone()).unwrap();
        CertificateAuthority::capture(&root).unwrap();
        let (source, raw) = observed(family, "large_team");
        let (case, check, sidecar) = records(&binder, &source, &raw);
        let (case, check) = (case.as_object().unwrap(), check.as_object().unwrap());

        assert!(verify(&root, case, check).unwrap().is_some());

        let wrong_id = replace(
            case,
            "case_id",
            JsonValue::String(format!("{family}-matrix-1")),
        );
        assert!(verify(&root, &wrong_id, check).is_err());

        let wrong_order = replace(
            case,
            "derivative_order",
            JsonValue::Number(JsonNumber::integer(0).unwrap()),
        );
        assert!(verify(&root, &wrong_order, check).is_err());

        let no_oracle = replace(
            case,
            "required_checks",
            JsonValue::Array(vec![JsonValue::String("vjp".into())]),
        );
        assert!(verify(&root, &no_oracle, check).is_err());

        let changed_seed = binder
            .write(("seed", "cases/changed-seed.bin", "bin"), &[0; 131_072])
            .unwrap();
        assert!(verify(&root, &replace(case, "seed_fixture", changed_seed), check).is_err());

        let mut wrong_raw = raw.clone();
        wrong_raw[10] ^= 1;
        let wrong_dump = binder
            .write(("raw", "results/changed-raw.bin", "bin"), &wrong_raw)
            .unwrap();
        let original_evidence = field(check, "evidence").unwrap().as_array().unwrap();
        let altered = replace(
            check,
            "evidence",
            JsonValue::Array(vec![wrong_dump, original_evidence[1].clone()]),
        );
        assert!(verify(&root, case, &altered).is_err());

        let wrong_parity = JsonValue::Object(replace(
            sidecar.as_object().unwrap(),
            "parity",
            JsonValue::String("claimed".into()),
        ));
        let altered = replace(
            check,
            "evidence",
            JsonValue::Array(vec![
                original_evidence[0].clone(),
                artifact(&binder, &wrong_parity),
            ]),
        );
        assert!(verify(&root, case, &altered).is_err());

        artifact(&binder, &sidecar);
        std::fs::write(
            root.join("certificates/proofs").join(PROOFS[0].name),
            b"tampered proof",
        )
        .unwrap();
        assert!(verify(&root, case, check).is_err());
        assert!(
            CertificateAuthority::from_run(&root).is_ok(),
            "old Pow authority must not require projection proofs"
        );

        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
#[ignore = "requires source-matched candidate/reference binaries and pinned native shim"]
fn projection_worker_rows_keep_raw_failures_certificates_oracles_and_neighbor_parity() {
    use crate::worker::{
        BackendKind, IsolatedWorker, MathMode, WorkerConfiguration, WorkerRole, WorkerSettings,
    };

    let directory = crate::support_ledger::workspace_root().join("target/debug");

    let spawn = |role, binary: &str| {
        let settings = WorkerSettings::new(4, MathMode::Strict, ProtocolLimits::DEFAULT);
        let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
        let mut worker = IsolatedWorker::spawn(&directory.join(binary), configuration).unwrap();
        worker.handshake(role).unwrap();
        worker
    };

    let mut candidate = spawn(WorkerRole::Candidate, "train-station-candidate");
    let mut reference = Some(spawn(WorkerRole::Reference, "train-station-reference"));

    let root = std::env::temp_dir().join(format!("projection-workers-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let authority = CertificateAuthority::capture(&root).unwrap();

    let mut checked = 0;
    for family in ["bmm_f64", "linear_f64"] {
        for scenario in ["large_team", "matrix"] {
            let case = crate::correctness::dtype_f64::family_cases(family)
                .unwrap()
                .into_iter()
                .find(|case| case.scenario == scenario && case.derivative_order == 1)
                .unwrap();

            let rows = crate::correctness::execute::run_case(
                (&mut candidate, &mut reference),
                &case,
                (true, Some(&authority)),
            )
            .unwrap();

            for kind in &case.checks {
                assert!(
                    rows.iter().any(|row| row.kind == *kind),
                    "{}: {kind:?}",
                    case.case_id
                );
            }

            for row in rows {
                if row.kind == CheckKind::Vjp && scenario == "large_team" {
                    assert_eq!(row.status, CheckStatus::Fail, "{}", case.case_id);
                    assert!(row.certified.is_some(), "{}", case.case_id);
                } else {
                    assert_eq!(
                        row.status,
                        CheckStatus::Pass,
                        "{}: {:?} {:?}",
                        case.case_id,
                        row.kind,
                        row.reason
                    );
                    assert!(row.certified.is_none());
                }
            }

            checked += 1;
        }
    }

    assert_eq!(checked, 4);
    drop(candidate);
    drop(reference);

    std::fs::remove_dir_all(root).unwrap();
}
