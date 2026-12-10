use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::worker::EncodedTensor;
#[test]
fn real_half_gate_rejects_codec_rounding_accumulator_and_gradient_faults() {
    let expected = EncodedTensor::new(vec![3], vec![0, 0x3c, 0, 0x80, 0x01, 0x04]);
    assert_eq!(
        compare_values(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&expected),
            ComparisonPolicy::I64
        )
        .status(),
        CheckStatus::Pass
    );

    for (position, mask) in [(0, 1), (1, 4), (3, 0x80), (4, 1)] {
        let mut bytes = expected.bytes().to_vec();
        bytes[position] ^= mask;
        let fault = EncodedTensor::new(vec![3], bytes);
        assert_eq!(
            compare_values(
                &[fault],
                std::slice::from_ref(&expected),
                ComparisonPolicy::I64
            )
            .status(),
            CheckStatus::Fail
        );
    }
}

#[test]
#[ignore = "requires pinned isolated workers and a fresh TS90_FINAL_CASE_EVIDENCE path"]
fn exact_attention_bf16_midpoint_native_gate_records_every_current_check() {
    use std::io::Write;
    use std::path::PathBuf;

    use crate::correctness::dtype_half::attention::native_midpoint::{FAMILY, SCENARIO};
    use crate::correctness::seed_cases_for as public_seed_cases_for;
    use crate::correctness::{CheckKind, SeedCase};
    use crate::report::{JsonValue, write_json};
    use crate::worker::{
        BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings,
    };

    let required = |name| {
        PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is required")))
    };
    let candidate_path = required("TS90_CANDIDATE_WORKER");
    let reference_path = required("TS90_REFERENCE_WORKER");
    let evidence_path = required("TS90_FINAL_CASE_EVIDENCE");
    let settings = WorkerSettings::DEFAULT.with_timeout_milliseconds(120_000);
    let spawn = |path: &std::path::Path, role| {
        let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
        let mut worker = IsolatedWorker::spawn(path, configuration).unwrap();
        worker.handshake(role).unwrap();
        worker
    };

    let mut candidate = spawn(&candidate_path, WorkerRole::Candidate);
    let mut reference = spawn(&reference_path, WorkerRole::Reference);

    let mut artifact = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(evidence_path)
        .unwrap();

    let mut write = |record: JsonValue| {
        write_json(&record, &mut artifact).unwrap();
        artifact.write_all(b"\n").unwrap();
        artifact.flush().unwrap();
        artifact.sync_all().unwrap();
    };

    write(gate_roles(&candidate_path, &reference_path, settings));
    let cases: Vec<SeedCase> = public_seed_cases_for(FAMILY, true)
        .unwrap()
        .into_iter()
        .filter(|case| case.scenario == SCENARIO && case.derivative_order == 0 && !case.gap)
        .filter(|case| {
            case.force_path.as_ref().is_none_or(|(name, _)| {
                matches!(
                    name.as_str(),
                    "attention_softmax_cpu_scalar"
                        | "attention_softmax_cpu_sse"
                        | "attention_softmax_cpu_avx2"
                )
            })
        })
        .collect();

    assert_eq!(
        cases.len(),
        4,
        "default and available scalar/SSE/AVX2 forward copies"
    );
    let mut failed = Vec::new();
    for case in cases {
        let checks = super::execute(&mut candidate, Some(&mut reference), &case, true).unwrap();
        write(gate_case(&case, &checks));
        assert_eq!(
            checks.iter().map(|row| row.kind).collect::<Vec<_>>(),
            case.checks
        );
        assert!(
            checks
                .iter()
                .any(|row| row.kind == CheckKind::AccuracyOracle)
        );
        assert!(
            checks
                .iter()
                .any(|row| row.kind == CheckKind::CanonicalInvariance)
        );
        assert!(checks.iter().any(|row| row.kind == CheckKind::ForwardValues
            && String::from_utf8_lossy(&row.evidence).contains("NativeRawParity")));
        for check in checks {
            if check.status != CheckStatus::Pass {
                failed.push((case.case_id.clone(), check.kind, check.status, check.reason));
            }
        }
    }

    assert!(failed.is_empty(), "{failed:?}");
}

fn text(value: impl Into<String>) -> crate::report::JsonValue {
    crate::report::JsonValue::String(value.into())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(result, "{byte:02x}").unwrap();
    }

    result
}

fn gate_roles(
    candidate: &std::path::Path,
    reference: &std::path::Path,
    settings: crate::worker::WorkerSettings,
) -> crate::report::JsonValue {
    use crate::report::JsonValue;

    let controller = std::env::current_exe().unwrap();
    let role = |name, path: &std::path::Path| {
        JsonValue::pairs(&[
            ("role", text(name)),
            ("path", text(path.to_str().unwrap())),
            ("sha256", text(crate::worker::file_sha256(path).unwrap())),
        ])
        .unwrap()
    };

    let environment = [
        "TRAIN_STATION_REFERENCE_NATIVE_DIR",
        "TRAIN_STATION_REFERENCE_ARCHIVE",
        "LD_LIBRARY_PATH",
        "ONEDNN_MAX_CPU_ISA",
        "DNNL_MAX_CPU_ISA",
        "ATEN_CPU_CAPABILITY",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RUST_TEST_THREADS",
    ]
    .into_iter()
    .map(|name| {
        (
            name.to_string(),
            std::env::var(name).map_or(JsonValue::Null, text),
        )
    })
    .collect();

    JsonValue::pairs(&[
        (
            "record_kind",
            text("attention_midpoint_exact_gate_roles_v1"),
        ),
        (
            "roles",
            JsonValue::Array(vec![
                role("controller_test", &controller),
                role("candidate", candidate),
                role("reference", reference),
            ]),
        ),
        ("backend", text("cpu")),
        ("settings", text(format!("{settings:?}"))),
        (
            "invariance_max_workers",
            text(if cfg!(feature = "parallel") { "4" } else { "1" }),
        ),
        (
            "profile",
            text(option_env!("TS_BUILD_PROFILE").unwrap_or("unspecified")),
        ),
        ("environment", JsonValue::object(environment).unwrap()),
    ])
    .unwrap()
}

fn gate_case(
    case: &crate::correctness::SeedCase,
    checks: &[super::CheckRow],
) -> crate::report::JsonValue {
    use crate::report::JsonValue;

    let strings = |values: &[String]| JsonValue::Array(values.iter().cloned().map(text).collect());
    let check_rows = checks
        .iter()
        .map(|check| {
            let check_id = format!(
                "{}-{}-{}",
                case.case_id,
                case.force_path
                    .as_ref()
                    .map_or(case.path.as_str(), |(name, _)| name.as_str()),
                check.kind.as_str()
            );
            JsonValue::pairs(&[
                ("check_id", text(check_id)),
                ("kind", text(check.kind.as_str())),
                ("status", text(check.status.as_str())),
                (
                    "reason",
                    check
                        .reason
                        .as_ref()
                        .map_or(JsonValue::Null, |reason| text(reason.clone())),
                ),
                (
                    "evidence_utf8",
                    text(String::from_utf8(check.evidence.clone()).unwrap()),
                ),
                ("evidence_hex", text(hex(&check.evidence))),
                (
                    "paths",
                    JsonValue::Array(
                        check
                            .paths
                            .iter()
                            .map(|path| {
                                JsonValue::pairs(&[
                                    ("name", text(path.name())),
                                    ("version", text(path.version())),
                                    ("configuration", text(path.configuration())),
                                    ("workers", text(path.workers().to_string())),
                                ])
                                .unwrap()
                            })
                            .collect(),
                    ),
                ),
            ])
            .unwrap()
        })
        .collect();

    let seed = case
        .seed
        .as_ref()
        .unwrap()
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();

    JsonValue::pairs(&[
        ("record_kind", text("attention_midpoint_exact_gate_case_v1")),
        ("case_id", text(case.case_id.clone())),
        ("family", text(case.family.clone())),
        ("scenario", text(case.scenario.clone())),
        ("derivative_order", text(case.derivative_order.to_string())),
        ("obligation_ids", strings(&case.obligation_ids)),
        ("path", text(case.path.clone())),
        (
            "force_path",
            case.force_path
                .as_ref()
                .map_or(JsonValue::Null, |(name, version)| {
                    JsonValue::Array(vec![text(name.clone()), text(version.clone())])
                }),
        ),
        (
            "declared_checks",
            JsonValue::Array(case.checks.iter().map(|kind| text(kind.as_str())).collect()),
        ),
        ("equivalence", text(case.equivalence)),
        ("contract_full", text(format!("{:?}", case.contract))),
        (
            "fixture_encoded_hex",
            text(hex(&case.fixture.encode().unwrap())),
        ),
        ("attributes_hex", text(hex(&case.attributes))),
        ("public_seed_f32_hex", text(hex(&seed))),
        ("checks", JsonValue::Array(check_rows)),
    ])
    .unwrap()
}
