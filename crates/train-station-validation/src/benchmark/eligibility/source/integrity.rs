//! Existing artifact and candidate identity checks, unchanged by certificate intake.

use std::path::Path;

use crate::report::JsonValue;
use crate::worker::file_sha256;

pub(super) fn verify_tree(value: &JsonValue, directory: &Path) -> bool {
    match value {
        JsonValue::Object(object) => {
            let hashed = match (
                object.get("path").and_then(JsonValue::as_str),
                object.get("sha256").and_then(JsonValue::as_str),
            ) {
                (Some(path), Some(expected)) => hash_matches(directory, path, expected),
                _ => true,
            };
            hashed
                && object
                    .fields()
                    .iter()
                    .all(|(_, child)| verify_tree(child, directory))
        }
        JsonValue::Array(items) => items.iter().all(|child| verify_tree(child, directory)),
        _ => true,
    }
}

fn hash_matches(directory: &Path, relative: &str, expected: &str) -> bool {
    if relative.split(['/', '\\']).any(|part| part == "..") {
        return false;
    }
    file_sha256(&directory.join(relative))
        .ok()
        .is_some_and(|actual| actual == expected)
}

pub(super) fn candidate_sha_matches(directory: &Path, candidate: &Path) -> bool {
    executable_sha_matches(&directory.join("engines/candidate.txt"), candidate)
}

pub(in crate::benchmark) fn reference_sha_matches(directory: &Path, reference: &Path) -> bool {
    executable_sha_matches(&directory.join("engines/reference.txt"), reference)
}

fn executable_sha_matches(descriptor: &Path, executable: &Path) -> bool {
    let text = std::fs::read_to_string(descriptor).unwrap_or_default();
    let Some(expected) = text.lines().find_map(|line| line.strip_prefix("sha256=")) else {
        return false;
    };
    file_sha256(executable)
        .ok()
        .is_some_and(|actual| actual == expected)
}
