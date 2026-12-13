//! Bounded artifact resolution and complete persisted-run verification.
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use crate::ValidationError;
use crate::report::fields::{get, identifier, object_of, schema_error};
use crate::report::{JsonObject, JsonValue, parse_json};
use crate::worker::file_sha256;

pub(crate) use crate::report::input::load_records;
const MAX_SUPPORTING_JSON_BYTES: usize = 128 * 1024 * 1024;
const MAX_ARTIFACTS: usize = 2_000_000;

pub(crate) fn io_error(error: std::io::Error) -> ValidationError {
    ValidationError::codec(error.to_string())
}

/// Verifies schema, terminal completeness, artifacts, and semantic references.
pub fn verify_bundle(directory: &Path) -> Result<(), ValidationError> {
    let records = load_records(&directory.join("report.jsonl"))?;
    verify_records(directory, &records)
}

pub(crate) fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, ValidationError> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(io_error)?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;

    if bytes.len() as u64 > limit {
        return Err(schema_error("artifact exceeds read budget"));
    }

    Ok(bytes)
}

/// Canonical resolution rejects parent components, drive prefixes and symlink escapes.
pub(crate) fn resolve(root: &Path, relative: &str) -> Result<PathBuf, ValidationError> {
    let path = Path::new(relative);

    if relative.contains('\\')
        || relative.contains(':')
        || path.is_absolute()
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(schema_error("artifact path escape"));
    }

    let resolved = root.join(path).canonicalize().map_err(io_error)?;

    if !resolved.starts_with(root) || !resolved.is_file() {
        return Err(schema_error(
            "artifact escapes declared root or is not a file",
        ));
    }

    Ok(resolved)
}

pub(crate) fn payload(value: &JsonValue) -> Result<&JsonObject, ValidationError> {
    object_of(get(object_of(value)?, "payload")?)
}

pub(crate) fn string<'a>(object: &'a JsonObject, key: &str) -> Result<&'a str, ValidationError> {
    identifier(get(object, key)?)
}

pub(crate) struct Artifacts {
    root: PathBuf,
    stores: HashMap<String, PathBuf>,
    checked: HashMap<PathBuf, (u64, String)>,
    inspected_json: HashSet<PathBuf>,
    json_depth: usize,
    json_budget: usize,
    index_budget: usize,
}

impl Artifacts {
    pub(crate) fn new(root: &Path, manifest: &JsonObject) -> Result<Self, ValidationError> {
        let mut stores = HashMap::new();
        for value in get(manifest, "artifact_stores")?
            .as_array()
            .expect("schema")
        {
            let object = object_of(value)?;
            let location = get(object, "location")?.as_str().expect("schema");
            let path = PathBuf::from(location);
            if !path.is_absolute()
                || stores
                    .insert(string(object, "store_id")?.to_string(), path)
                    .is_some()
            {
                return Err(schema_error("invalid or duplicate artifact store"));
            }
        }

        Ok(Self {
            root: root.canonicalize().map_err(io_error)?,
            stores,
            checked: HashMap::new(),
            inspected_json: HashSet::new(),
            json_depth: 0,
            json_budget: MAX_SUPPORTING_JSON_BYTES,
            index_budget: 1024 * 1024 * 1024,
        })
    }

    fn cache(&mut self, path: &Path, size: u64) -> Result<(), ValidationError> {
        if self.checked.len() >= MAX_ARTIFACTS {
            return Err(schema_error("artifact count exceeds budget"));
        }

        // Path bytes, digest storage, hash-table capacity and allocation headers.
        self.index_budget = self
            .index_budget
            .checked_sub(path.as_os_str().len() + 320)
            .ok_or_else(|| schema_error("artifact index exceeds byte budget"))?;
        self.checked
            .insert(path.to_owned(), (size, file_sha256(path)?));

        Ok(())
    }

    pub(crate) fn path(&self, value: &JsonValue) -> Result<PathBuf, ValidationError> {
        let object = object_of(value)?;

        let root = if let Some(store) = object.get("store_id") {
            self.stores
                .get(identifier(store)?)
                .ok_or_else(|| schema_error("unknown artifact store"))?
        } else {
            &self.root
        };

        resolve(
            root,
            get(object, "path")?.as_str().expect("schema artifact"),
        )
    }

    fn audit_descriptor(&mut self, path: &Path) -> Result<(), ValidationError> {
        let bytes = read_bounded(path, 16 * 1024 * 1024)?;
        let Ok(body) = std::str::from_utf8(&bytes) else {
            return Ok(());
        };

        let field = |key| body.lines().find_map(|line| line.strip_prefix(key));
        let (Some(target), Some(hash), Some(size)) =
            (field("path="), field("sha256="), field("byte_length="))
        else {
            return Ok(());
        };

        let target = PathBuf::from(target).canonicalize().map_err(io_error)?;
        let metadata = std::fs::metadata(&target).map_err(io_error)?;

        if !metadata.is_file() || metadata.len() > 8 * 1024 * 1024 * 1024 {
            return Err(schema_error("descriptor target is not a bounded file"));
        }

        if !self.checked.contains_key(&target) {
            self.cache(&target, metadata.len())?;
        }

        if self.checked[&target].0.to_string() != size || self.checked[&target].1 != hash {
            return Err(schema_error(
                "referenced executable/library/archive changed since capture",
            ));
        }

        Ok(())
    }

    pub(crate) fn audit(&mut self, value: &JsonValue) -> Result<(), ValidationError> {
        match value {
            JsonValue::Object(object) => {
                if object.contains("artifact_id") {
                    super::fields::artifact(value, true)?;
                    let path = self.path(value)?;
                    let expected_size = get(object, "byte_length")?
                        .as_number()
                        .expect("schema")
                        .as_integer()
                        .expect("schema") as u64;
                    let expected_hash = get(object, "sha256")?.as_str().ok_or_else(|| {
                        schema_error("artifact checksum required for verification")
                    })?;

                    if !self.checked.contains_key(&path) {
                        let size = std::fs::metadata(&path).map_err(io_error)?.len();
                        self.cache(&path, size)?;
                    }

                    let (size, hash) = &self.checked[&path];
                    if *size != expected_size || hash != expected_hash {
                        return Err(schema_error("artifact size/checksum mismatch"));
                    }

                    if get(object, "format")?.as_str() == Some("txt") {
                        self.audit_descriptor(&path)?;
                    }

                    if get(object, "format")?.as_str() == Some("json")
                        && self.inspected_json.insert(path.clone())
                    {
                        if self.json_depth == 16 {
                            return Err(schema_error(
                                "supporting JSON artifact depth exceeds limit",
                            ));
                        }

                        let bytes = read_bounded(&path, 16 * 1024 * 1024)?;
                        self.json_budget =
                            self.json_budget.checked_sub(bytes.len()).ok_or_else(|| {
                                schema_error("supporting JSON artifact bytes exceed limit")
                            })?;

                        let nested = parse_json(&bytes)?;
                        self.json_depth += 1;
                        let result = self.audit(&nested);
                        self.json_depth -= 1;
                        result?;
                    }
                }

                for (_, child) in object.fields() {
                    self.audit(child)?;
                }
            }
            JsonValue::Array(items) => {
                for child in items {
                    self.audit(child)?;
                }
            }
            _ => {}
        }

        Ok(())
    }
}

pub(crate) fn verify_records(root: &Path, records: &[JsonValue]) -> Result<(), ValidationError> {
    let manifest = payload(&records[0])?;
    let summary = payload(records.last().expect("validated report"))?;

    if string(summary, "completion")? != "complete" {
        return Err(schema_error("report execution is incomplete"));
    }

    let mut artifacts = Artifacts::new(root, manifest)?;
    for record in records {
        artifacts.audit(record)?;
    }

    super::semantic::verify(root, records, &mut artifacts)?;

    let mut sources = HashSet::new();
    for source in get(manifest, "validation_sources")?
        .as_array()
        .expect("schema")
    {
        let object = object_of(source)?;
        let run = string(object, "run_id")?;

        if !sources.insert(run) {
            return Err(schema_error("duplicate validation source"));
        }

        let source_path = artifacts.path(get(object, "report")?)?;
        let source_records = load_records(&source_path)?;

        // Sources must be correctness reports, never recursive source graphs.
        let source_manifest = payload(&source_records[0])?;
        if !get(source_manifest, "validation_sources")?
            .as_array()
            .expect("schema")
            .is_empty()
        {
            return Err(schema_error("nested validation sources are not eligible"));
        }

        if string(object_of(&source_records[0])?, "run_id")? != run {
            return Err(schema_error("validation source run identity mismatch"));
        }

        verify_records(
            source_path.parent().expect("report parent"),
            &source_records,
        )?;
        super::semantic_sources::verify(
            (root, source_path.parent().expect("source report parent")),
            (records, &source_records),
            run,
        )?;
    }

    Ok(())
}
