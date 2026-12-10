use super::*;

fn audit_artifacts(root: &Path, report: &[u8]) -> Result<(), ValidationError> {
    let mut checked = std::collections::HashMap::new();

    for line in report
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        audit_value(root, &crate::report::parse_json(line)?, &mut checked)?;
    }

    Ok(())
}

fn audit_value(
    root: &Path,
    value: &JsonValue,
    checked: &mut std::collections::HashMap<String, (u64, String)>,
) -> Result<(), ValidationError> {
    match value {
        JsonValue::Object(object) => {
            if object.contains("artifact_id") {
                let relative = object
                    .get("path")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        ValidationError::new(ValidationErrorKind::Codec, "artifact has no path")
                    })?;
                let path = Path::new(relative);

                if path.is_absolute()
                    || path.components().any(|part| {
                        matches!(
                            part,
                            std::path::Component::ParentDir | std::path::Component::CurDir
                        )
                    })
                {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Codec,
                        format!("artifact path escapes report: {relative}"),
                    ));
                }

                let expected_length = object
                    .get("byte_length")
                    .and_then(JsonValue::as_number)
                    .and_then(|number| number.as_integer())
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        ValidationError::new(
                            ValidationErrorKind::Codec,
                            format!("artifact lacks byte length: {relative}"),
                        )
                    })?;

                let digest = object
                    .get("sha256")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        ValidationError::new(
                            ValidationErrorKind::Codec,
                            format!("artifact lacks SHA-256: {relative}"),
                        )
                    })?;

                if !checked.contains_key(relative) {
                    let target = root.join(path);
                    checked.insert(
                        relative.to_string(),
                        (
                            target.metadata().map_err(io_error)?.len(),
                            file_sha256(&target)?,
                        ),
                    );
                }

                let (length, actual) = checked.get(relative).expect("cached artifact");
                if *length != expected_length || actual != digest {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Codec,
                        format!("artifact length or SHA-256 mismatch: {relative}"),
                    ));
                }
            }

            for (_, child) in object.fields() {
                audit_value(root, child, checked)?;
            }
        }
        JsonValue::Array(items) => {
            for child in items {
                audit_value(root, child, checked)?;
            }
        }
        _ => {}
    }

    Ok(())
}

#[test]
fn artifact_audit_rejects_placeholders_and_changed_bytes() {
    let root = std::env::temp_dir().join(format!("ts80-artifact-audit-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("source.txt"), b"observed").unwrap();
    let sha = file_sha256(&root.join("source.txt")).unwrap();
    let record = format!(
        "{{\"artifact_id\":\"source\",\"path\":\"source.txt\",\"format\":\"txt\",\"byte_length\":8,\"sha256\":\"{sha}\"}}\n"
    );

    assert!(audit_artifacts(&root, record.as_bytes()).is_ok());
    assert!(
        audit_artifacts(
            &root,
            record
                .replace("\"byte_length\":8", "\"byte_length\":1")
                .as_bytes()
        )
        .is_err()
    );
    assert!(audit_artifacts(&root, record.replace(&sha, "placeholder").as_bytes()).is_err());

    std::fs::write(root.join("source.txt"), b"changed!").unwrap();
    assert!(audit_artifacts(&root, record.as_bytes()).is_err());
}
