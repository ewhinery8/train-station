//! Run-owned reviewed proof replay mutations; no ephemeral target evidence required.

use std::path::Path;

use super::{classify, fixture};
use crate::correctness::artifacts::ArtifactBinder;
use crate::correctness::certificates::evidence::verify_report_exception;
use crate::correctness::certificates::{CertificateAuthority, authority};
use crate::correctness::derivatives::encoded_f32;
use crate::correctness::report_json::comparison_json;
use crate::correctness::{ComparisonPolicy, compare_grads};
use crate::report::{JsonObject, JsonValue, write_json};
use crate::worker::GradSlot;

fn replace(object: &JsonObject, key: &str, value: JsonValue) -> JsonObject {
    JsonObject::from_fields(
        object
            .fields()
            .iter()
            .map(|(name, old)| {
                (
                    name.clone(),
                    if name == key {
                        value.clone()
                    } else {
                        old.clone()
                    },
                )
            })
            .collect(),
    )
    .unwrap()
}

fn raw_dump(candidate: f32, reference: f32) -> Vec<u8> {
    let mut dump = Vec::new();
    for (tag, value) in [(b'C', candidate), (b'R', reference)] {
        dump.push(tag);
        dump.extend_from_slice(&2u32.to_le_bytes());
        dump.push(1);
        dump.extend_from_slice(&4u32.to_le_bytes());
        dump.extend_from_slice(&value.to_le_bytes());
        dump.extend_from_slice(&[0; 5]);
    }

    dump
}

fn write_json_artifact(binder: &ArtifactBinder, value: &JsonValue) -> JsonValue {
    let mut bytes = Vec::new();
    write_json(value, &mut bytes).unwrap();

    binder
        .write(
            ("native-error-raw", "results/raw.native-error.json", "json"),
            &bytes,
        )
        .unwrap()
}

fn replace_evidence(check: &JsonObject, certificate: JsonValue) -> JsonObject {
    let raw = check.get("evidence").unwrap().as_array().unwrap()[0].clone();
    replace(check, "evidence", JsonValue::Array(vec![raw, certificate]))
}

fn rejection(root: &Path, case: &JsonObject, check: &JsonObject) {
    assert!(verify_report_exception(root, case, check).is_err());
}

#[test]
fn pinned_artifact_reverification_rejects_tuple_seed_slot_and_hash_mutants() {
    let root =
        std::env::temp_dir().join(format!("train-station-cert-replay-{}", std::process::id()));
    let binder = ArtifactBinder::new(root.clone()).unwrap();
    CertificateAuthority::capture(&root).unwrap();

    for name in [
        "projection-bmm-proof-v1.json",
        "projection-linear-proof-v1.json",
    ] {
        std::fs::remove_file(root.join("certificates/proofs").join(name)).unwrap();
    }

    let (case, check, sidecar) = scenario(&binder);
    let (case, check) = (case.as_object().unwrap(), check.as_object().unwrap());

    assert!(
        verify_report_exception(&root, case, check)
            .unwrap()
            .is_some()
    );

    mutate_claims((&binder, &root), (case, check), &sidecar);
    let good = replace_evidence(check, write_json_artifact(&binder, &sidecar));

    let changed_seed = binder
        .write(
            ("seed", "cases/changed-seed.bin", "bin"),
            &0.5f32.to_le_bytes(),
        )
        .unwrap();
    rejection(&root, &replace(case, "seed_fixture", changed_seed), &good);

    let changed_tuple = fixture(-2.0, 33554432.0, false);
    let changed_tuple = binder
        .write(
            ("fixture", "cases/changed-tuple.bin", "bin"),
            &changed_tuple.encode().unwrap(),
        )
        .unwrap();
    rejection(&root, &replace(case, "fixture", changed_tuple), &good);

    let wrong_hash = replace(
        good.get("evidence").unwrap().as_array().unwrap()[1]
            .as_object()
            .unwrap(),
        "sha256",
        JsonValue::String("0".repeat(64)),
    );
    rejection(
        &root,
        case,
        &replace_evidence(&good, JsonValue::Object(wrong_hash)),
    );

    std::fs::write(
        root.join("certificates/proofs")
            .join(authority::PROOFS[0].name),
        b"tampered proof",
    )
    .unwrap();
    rejection(&root, case, &good);

    std::fs::remove_dir_all(root).unwrap();
}

fn mutate_claims(
    location: (&ArtifactBinder, &Path),
    records: (&JsonObject, &JsonObject),
    sidecar: &JsonValue,
) {
    let (binder, root) = location;
    let (case, check) = records;
    let sidecar = sidecar.as_object().unwrap();
    let original = sidecar.get("lanes").unwrap().as_array().unwrap()[0]
        .as_object()
        .unwrap();

    for (field, integer) in [
        ("gradient_slot", 1),
        ("seed_bits", 1056964608),
        ("base_bits", 3221225472),
        ("candidate_bits", 3422552067),
    ] {
        let value = JsonValue::Number(crate::report::JsonNumber::integer(integer).unwrap());
        let lane = JsonValue::Object(replace(original, field, value));
        let changed = JsonValue::Object(replace(sidecar, "lanes", JsonValue::Array(vec![lane])));
        let check = replace_evidence(check, write_json_artifact(binder, &changed));
        rejection(root, case, &check);
    }
}

fn scenario(binder: &ArtifactBinder) -> (JsonValue, JsonValue, JsonValue) {
    let original_fixture = fixture(-1.0, 33554432.0, false);
    let input = binder
        .write(
            ("fixture", "cases/unit/fixture.bin", "bin"),
            &original_fixture.encode().unwrap(),
        )
        .unwrap();
    let attributes = binder
        .write(("attributes", "cases/unit/attributes.bin", "bin"), &[])
        .unwrap();
    let seed = binder
        .write(
            ("seed", "cases/unit/seed.bin", "bin"),
            &1.0f32.to_le_bytes(),
        )
        .unwrap();
    let contract = binder
        .write(
            ("contract", "cases/unit/contract.txt", "txt"),
            b"pow@1.0.0\n",
        )
        .unwrap();

    let inputs = JsonValue::Array(vec![
        input.clone(),
        attributes.clone(),
        seed.clone(),
        contract.clone(),
    ]);

    let case = JsonValue::pairs(&[
        ("case_id", JsonValue::String("unit".to_string())),
        ("operation", JsonValue::String("pow".to_string())),
        ("semantic_version", JsonValue::String("1.0.0".to_string())),
        ("fixture", input),
        ("attributes", attributes),
        ("seed_fixture", seed),
        ("contract", contract),
    ])
    .unwrap();

    let raw = binder
        .write(
            ("raw", "results/raw.bin", "bin"),
            &raw_dump(-33554432.0, 33554432.0),
        )
        .unwrap();

    let certificate = classify((-1.0, 33554432.0, 1.0), (-33554432.0, 33554432.0), false).unwrap();
    let sidecar = certificate.json(raw.clone(), inputs).unwrap();

    let candidate = [
        GradSlot::Defined(encoded_f32(vec![1], &[-33554432.0])),
        GradSlot::Unused,
    ];
    let reference = [
        GradSlot::Defined(encoded_f32(vec![1], &[33554432.0])),
        GradSlot::Unused,
    ];

    let comparison = compare_grads(&candidate, &reference, ComparisonPolicy::F32_IEEE);
    let check = JsonValue::pairs(&[
        ("check_id", JsonValue::String("raw".to_string())),
        ("check_kind", JsonValue::String("vjp".to_string())),
        ("case_id", JsonValue::String("unit".to_string())),
        ("status", JsonValue::String("fail".to_string())),
        (
            "reason",
            JsonValue::String(comparison.reason().unwrap().to_string()),
        ),
        (
            "comparison",
            comparison_json(Some(&comparison), ComparisonPolicy::F32_IEEE).unwrap(),
        ),
        (
            "evidence",
            JsonValue::Array(vec![raw, write_json_artifact(binder, &sidecar)]),
        ),
    ])
    .unwrap();

    (case, check, sidecar)
}
