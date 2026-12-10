use super::{PROVENANCE_LIMITS, array, object, read_provenance};

#[test]
fn full_census_python_provenance_preserves_every_receipt_beyond_default_decoded_budget() {
    let path = std::env::temp_dir().join(format!(
        "b3-full-python-provenance-{}.json",
        std::process::id()
    ));

    let digest = "a".repeat(64);
    let case_prefix = "functional-item-vjp-retained-parent-only-scalar-F32-packed-512x512-k64-forward_backward-caller-only-w4";
    let mut bytes = String::from("{\"admissions\":[");
    for index in 0..16_864 {
        if index != 0 {
            bytes.push(',');
        }
        bytes.push_str(&format!(
            "{{\"case_id\":\"{case_prefix}-{index}\",\"request_sha256\":\"{digest}\",\"fixture_sha256\":\"{digest}\",\"receipt_sha256\":\"{digest}\",\"effective_workers\":4}}"
        ));
    }

    bytes.push_str("],\"requests\":[]}");
    assert!(bytes.len() < PROVENANCE_LIMITS.max_frame());

    let Err(error) = crate::report::parse_json(bytes.as_bytes()) else {
        panic!("full frozen identifiers exceed the default decoded budget");
    };
    assert!(error.to_string().contains("decoded allocation exceeds"));

    std::fs::write(&path, &bytes).unwrap();
    let value = read_provenance(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let record = object(&value).unwrap();
    let admissions = array(record, "admissions").unwrap();
    assert_eq!(admissions.len(), 16_864);
    assert!(array(record, "requests").unwrap().is_empty());

    for (index, admission) in admissions.iter().enumerate() {
        let admission = object(admission).unwrap();
        assert_eq!(
            super::text(admission, "case_id").unwrap(),
            format!("{case_prefix}-{index}")
        );
        for key in ["request_sha256", "fixture_sha256", "receipt_sha256"] {
            assert_eq!(super::text(admission, key).unwrap(), digest);
        }
        assert_eq!(super::integer(admission, "effective_workers").unwrap(), 4);
    }
}

#[test]
fn python_provenance_retains_input_decode_and_strict_json_limits() {
    let path = std::env::temp_dir().join(format!(
        "b3-bounded-python-provenance-{}.json",
        std::process::id()
    ));

    std::fs::write(&path, vec![b' '; PROVENANCE_LIMITS.max_frame() + 1]).unwrap();
    assert!(read_provenance(&path).is_err());

    // A compact array can exhaust decoded capacity while encoded bytes remain bounded.
    let count =
        PROVENANCE_LIMITS.max_decoded_alloc() / std::mem::size_of::<crate::report::JsonValue>() + 1;
    let bytes = format!("[{}null]", "null,".repeat(count));

    assert!(bytes.len() < PROVENANCE_LIMITS.max_frame());
    std::fs::write(&path, bytes).unwrap();
    let error = read_provenance(&path).unwrap_err();
    assert!(error.to_string().contains("decoded allocation exceeds"));

    for malformed in [
        "{\"admissions\":[],\"admissions\":[]}".to_string(),
        "{\"admissions\":[]} null".to_string(),
        format!("{}null{}", "[".repeat(65), "]".repeat(65)),
    ] {
        std::fs::write(&path, malformed).unwrap();
        assert!(read_provenance(&path).is_err());
    }

    std::fs::remove_file(path).unwrap();
}
