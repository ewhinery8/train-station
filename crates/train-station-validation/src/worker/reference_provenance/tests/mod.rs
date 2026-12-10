//! Critical counterexamples for packaging identities and audit evidence scopes.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::report::{JsonNumber, write_json};

fn temporary(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "ts-reference-provenance-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn identity(path: &Path) -> JsonValue {
    JsonValue::pairs(&[
        (
            "path",
            string(path.canonicalize().unwrap().to_str().unwrap()),
        ),
        (
            "bytes",
            JsonValue::Number(JsonNumber::integer(path.metadata().unwrap().len() as i64).unwrap()),
        ),
        ("sha256", string(&file_sha256(path).unwrap())),
    ])
    .unwrap()
}

fn fixture(root: &Path) -> (String, String) {
    let shim = root.join("shim.so");
    fs::write(
        &shim,
        b"private metadata fixture; not a loadable native library",
    )
    .unwrap();

    let library = root.join("fixture-library.so");
    fs::write(&library, b"original safe temporary library bytes").unwrap();

    let metadata = [
        "build-hash",
        "build-version",
        "include/torch/headeronly/version.h",
        "share/cmake/Torch/TorchConfig.cmake",
        "include/ATen/Config.h",
    ]
    .into_iter()
    .map(|name| (name.to_string(), identity(&prefix().join(name))))
    .collect();

    let audit = JsonValue::pairs(&[
        ("shim", identity(&shim)),
        ("installed_metadata", JsonValue::object(metadata).unwrap()),
        (
            "installed_build_hash",
            string(&declaration(&prefix().join("build-hash")).unwrap()),
        ),
        (
            "installed_build_version",
            string(&declaration(&prefix().join("build-version")).unwrap()),
        ),
        (
            "expected_linkage_method",
            string("ldd fixture; expected resolution only"),
        ),
        (
            "resolved_linked_libraries",
            JsonValue::Array(vec![identity(&library)]),
        ),
        (
            "observed_non_timed_probe_linkage",
            JsonValue::pairs(&[("scope", string("named non-timed private probe"))]).unwrap(),
        ),
        (
            "actual_timed_child_linkage",
            JsonValue::pairs(&[("available", JsonValue::Bool(false))]).unwrap(),
        ),
    ])
    .unwrap();

    let mut bytes = Vec::new();
    write_json(&audit, &mut bytes).unwrap();

    let record = format!(
        "path={}\nsha256={}\n",
        shim.display(),
        file_sha256(&shim).unwrap()
    );

    (String::from_utf8(bytes).unwrap(), record)
}

#[test]
fn declared_source_revision_is_not_a_config_digest() {
    let record = build_record().unwrap();
    verify_build_record(&record).unwrap();

    let revision = declaration(&prefix().join("build-hash")).unwrap();
    assert_eq!(field(&record, "source_revision").unwrap(), revision);
    let config = file_sha256(&prefix().join("share/cmake/Torch/TorchConfig.cmake")).unwrap();
    assert_ne!(revision, config);

    let wrong = record.replace(
        &format!("source_revision={revision}"),
        &format!("source_revision={config}"),
    );
    assert_eq!(
        verify_build_record(&wrong).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );
}

#[test]
fn supplied_audit_is_copied_exactly_and_seed_mutation_is_rejected() {
    let root = temporary("copy");
    let (body, shim) = fixture(&root);
    let source = root.join("supplied.json");
    fs::write(&source, &body).unwrap();

    let seed = root.join("seed");
    let note = capture(&seed, &source, &shim).unwrap();
    assert!(note.contains("actual_timed_child_linkage=unavailable"));
    assert_eq!(fs::read(seed.join(AUDIT_NAME)).unwrap(), body.as_bytes());
    fs::write(seed.join("linkage.txt"), note).unwrap();

    let output = root.join("output");
    copy_optional(&seed, &output, &shim).unwrap();
    assert_eq!(fs::read(output.join(AUDIT_NAME)).unwrap(), body.as_bytes());

    fs::write(seed.join(AUDIT_NAME), format!("{body}\n")).unwrap();
    assert_eq!(
        copy_optional(&seed, &output, &shim).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn stale_shim_config_headers_and_build_declaration_fail_setup() {
    let root = temporary("stale");
    let (body, shim) = fixture(&root);
    verify_audit(body.as_bytes(), &shim).unwrap();

    for relative in [
        "build-hash",
        "build-version",
        "include/torch/headeronly/version.h",
        "share/cmake/Torch/TorchConfig.cmake",
        "include/ATen/Config.h",
    ] {
        let hash = file_sha256(&prefix().join(relative)).unwrap();
        let stale = body.replacen(&hash, "stale-audit-digest", 1);
        assert_eq!(
            verify_audit(stale.as_bytes(), &shim).unwrap_err().kind(),
            ValidationErrorKind::Setup,
            "{relative}"
        );
    }

    let hash = field(&shim, "sha256").unwrap();
    let stale = body.replacen(hash, "stale-shim-digest", 1);
    assert_eq!(
        verify_audit(stale.as_bytes(), &shim).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );

    let revision = declaration(&prefix().join("build-hash")).unwrap();
    let stale = body.replacen(
        &format!("\"installed_build_hash\":\"{revision}\""),
        "\"installed_build_hash\":\"another-build\"",
        1,
    );
    assert_eq!(
        verify_audit(stale.as_bytes(), &shim).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );

    let false_scope = body.replacen("\"available\":false", "\"available\":true", 1);
    assert_eq!(
        verify_audit(false_scope.as_bytes(), &shim)
            .unwrap_err()
            .kind(),
        ValidationErrorKind::Setup
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn absent_audit_stays_unavailable_and_unreferenced_bytes_are_ignored() {
    let root = temporary("absent");
    fs::write(root.join("linkage.txt"), unavailable_note()).unwrap();
    fs::create_dir_all(root.join("engines")).unwrap();
    fs::write(root.join(AUDIT_NAME), b"stale unreferenced bytes").unwrap();

    let destination = root.join("output");
    let note = copy_optional(&root, &destination, "native unavailable").unwrap();

    assert!(note.contains("reference_linkage_evidence=unavailable"));
    assert!(!destination.join(AUDIT_NAME).exists());

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn strict_request_does_not_claim_native_strict_enforcement() {
    let settings = settings().unwrap();
    assert_eq!(
        member(&settings, "strict_descriptor_enforced")
            .unwrap()
            .as_bool(),
        Some(false)
    );
    assert_eq!(
        text(member(&settings, "effective_math_mode").unwrap()).unwrap(),
        "aten-default"
    );
    assert!(
        text(member(&settings, "timed_floating_environment").unwrap())
            .unwrap()
            .contains("unobserved")
    );
}

#[test]
#[ignore = "requires the explicit optional installed linkage audit input"]
fn supplied_installed_audit_matches_fresh_cohort() {
    let path = std::env::var_os(AUDIT_ENV).expect("explicit audit input required");
    let body = fs::read(&path).unwrap();
    let audit = parse_json(&body).unwrap();
    let shim = member(&audit, "shim").unwrap();

    let record = format!(
        "path={}\nsha256={}\n",
        text(member(shim, "path").unwrap()).unwrap(),
        text(member(shim, "sha256").unwrap()).unwrap()
    );

    let root = temporary("installed");
    let note = capture_optional(&root, &record).unwrap();

    assert_eq!(fs::read(root.join(AUDIT_NAME)).unwrap(), body);
    assert!(note.contains("actual_timed_child_linkage=unavailable"));

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn stale_supplied_library_bytes_fail_setup() {
    let root = temporary("library");
    let (body, shim) = fixture(&root);
    verify_audit(body.as_bytes(), &shim).unwrap();

    fs::write(
        root.join("fixture-library.so"),
        b"changed safe temporary library bytes",
    )
    .unwrap();

    assert_eq!(
        verify_audit(body.as_bytes(), &shim).unwrap_err().kind(),
        ValidationErrorKind::Setup
    );

    fs::remove_dir_all(root).unwrap();
}
