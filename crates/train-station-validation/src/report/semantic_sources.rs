//! A source pass is eligible only for the exact immutable work and artifacts.
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::ValidationError;
use crate::report::bundle::{Artifacts, payload, read_bounded, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::{JsonObject, JsonValue};

/// The immutable validation run a benchmark report cites, with its indexed records.
struct Source<'a> {
    run: &'a str,
    manifest: &'a JsonObject,
    source_manifest: &'a JsonObject,
    source_index: HashMap<&'a str, &'a JsonValue>,
    source_cases: HashMap<&'a str, &'a JsonValue>,
    current_cases: HashMap<&'a str, &'a JsonValue>,
}

/// Check kinds and kernel/configuration paths that the source run proved for one sample.
#[derive(Default)]
struct Evidence<'a> {
    kinds: HashSet<&'a str>,
    paths: HashSet<String>,
}

pub(super) fn verify(
    context: (&Path, &Path),
    runs: (&[JsonValue], &[JsonValue]),
    run: &str,
) -> Result<(), ValidationError> {
    let (root, source_root) = context;
    let (records, source) = runs;
    let summary = payload(source.last().expect("source"))?;

    if string(summary, "status")? != "pass" {
        return Err(schema_error("validation source is not passing"));
    }

    let source_manifest = payload(&source[0])?;
    let manifest = payload(&records[0])?;
    let current_artifacts = Artifacts::new(root, manifest)?;
    let source_artifacts = Artifacts::new(source_root, source_manifest)?;

    verify_matching_build(
        (manifest, &current_artifacts),
        (source_manifest, &source_artifacts),
    )?;

    let source = Source {
        run,
        manifest,
        source_manifest,
        source_index: index(source, "record_id", None)?,
        source_cases: index(source, "case_id", Some("case_definition"))?,
        current_cases: index(records, "case_id", Some("case_definition"))?,
    };

    for record in records {
        if string(object_of(record)?, "kind")? != "benchmark_sample" {
            continue;
        }
        let sample = payload(record)?;
        let eligible =
            string(object_of(get(sample, "roofline")?)?, "oracle_eligibility")? == "eligible";
        let evidence = source.collect_evidence(sample, eligible)?;
        verify_observed_coverage((records, sample), &current_artifacts, (eligible, &evidence))?;
    }

    Ok(())
}

/// The source run used the same executables, protocol, fixture format and hardware facts.
fn verify_matching_build(
    current: (&JsonObject, &Artifacts),
    source: (&JsonObject, &Artifacts),
) -> Result<(), ValidationError> {
    let (manifest, current_artifacts) = current;
    let (source_manifest, source_artifacts) = source;

    for role in ["candidate", "reference"] {
        if engine_identity(manifest, current_artifacts, role)?
            != engine_identity(source_manifest, source_artifacts, role)?
        {
            return Err(schema_error("source executable identity mismatch"));
        }
    }

    for key in ["protocol_version", "fixture_format_version"] {
        if get(manifest, key)? != get(source_manifest, key)? {
            return Err(schema_error("source protocol/fixture version mismatch"));
        }
    }

    let current_environment = object_of(get(manifest, "environment")?)?;
    let source_environment = object_of(get(source_manifest, "environment")?)?;
    for key in ["operating_system", "architecture"] {
        if get(current_environment, key)? != get(source_environment, key)? {
            return Err(schema_error("source environment mismatch"));
        }
    }

    if get(object_of(get(current_environment, "details")?)?, "sha256")?
        != get(object_of(get(source_environment, "details")?)?, "sha256")?
    {
        return Err(schema_error("source hardware/control facts mismatch"));
    }

    Ok(())
}

impl<'a> Source<'a> {
    /// Checks every reference of `sample` into this run and gathers what it proves.
    fn collect_evidence(
        &self,
        sample: &JsonObject,
        eligible: bool,
    ) -> Result<Evidence<'a>, ValidationError> {
        let current_case = payload(self.current_cases[string(sample, "case_id")?])?;
        let mut evidence = Evidence::default();

        for reference in get(sample, "validation_references")?
            .as_array()
            .expect("schema")
        {
            let reference = object_of(reference)?;
            if string(reference, "run_id")? != self.run {
                continue;
            }

            let selected = self
                .source_index
                .get(string(reference, "record_id")?)
                .ok_or_else(|| schema_error("unknown validation source record"))?;

            if !eligible {
                if string(object_of(selected)?, "kind")? != "run_summary"
                    && string(payload(selected)?, "status")? != "pass"
                {
                    return Err(schema_error("nonpassing diagnostic source"));
                }
                continue;
            }

            if string(object_of(selected)?, "kind")? != "validation_result"
                || string(payload(selected)?, "status")? != "pass"
            {
                return Err(schema_error(
                    "eligible sample references nonpassing or nonvalidation evidence",
                ));
            }

            let result = payload(selected)?;
            let source_case = payload(self.source_cases[string(result, "case_id")?])?;
            self.verify_same_work(sample, (current_case, source_case))?;

            for selection in get(result, "selected_paths")?.as_array().expect("schema") {
                let selection = object_of(selection)?;
                for path in get(selection, "path_ids")?.as_array().expect("schema") {
                    evidence
                        .paths
                        .insert(configuration(path.as_str().expect("schema")).to_string());
                }
            }

            evidence.kinds.insert(string(result, "check_kind")?);
        }

        Ok(evidence)
    }

    /// The passing source case ran the same operation, bytes, numerical profile and gradients.
    fn verify_same_work(
        &self,
        sample: &JsonObject,
        cases: (&JsonObject, &JsonObject),
    ) -> Result<(), ValidationError> {
        let (current_case, source_case) = cases;

        for key in ["operation", "semantic_version"] {
            if get(current_case, key)? != get(source_case, key)? {
                return Err(schema_error("source operation/version mismatch"));
            }
        }

        for key in ["fixture", "attributes", "contract"] {
            if get(object_of(get(current_case, key)?)?, "sha256")?
                != get(object_of(get(source_case, key)?)?, "sha256")?
            {
                return Err(schema_error(
                    "source fixture/attributes/contract bytes mismatch",
                ));
            }
        }

        let current_profile = profile(self.manifest, string(sample, "profile_id")?)?;
        let source_profile = profile(self.source_manifest, string(source_case, "profile_id")?)?;

        for key in ["math_mode", "precision"] {
            if get(current_profile, key)? != get(source_profile, key)? {
                return Err(schema_error("source numerical profile mismatch"));
            }
        }

        let scope = object_of(get(sample, "scope")?)?;
        if is_backward_scope(scope)?
            && (get(current_case, "gradient_inputs")? != get(source_case, "gradient_inputs")?
                || get(object_of(get(current_case, "seed_fixture")?)?, "sha256")?
                    != get(object_of(get(source_case, "seed_fixture")?)?, "sha256")?)
        {
            return Err(schema_error(
                "source requested gradients/cotangent bytes mismatch",
            ));
        }

        Ok(())
    }
}

/// An eligible sample needs forward, oracle, observed-path and (for backward scopes) VJP proof.
fn verify_observed_coverage(
    context: (&[JsonValue], &JsonObject),
    artifacts: &Artifacts,
    proof: (bool, &Evidence<'_>),
) -> Result<(), ValidationError> {
    let (_, sample) = context;
    let (eligible, Evidence { kinds, paths }) = proof;

    if eligible {
        if !kinds.contains("forward_values")
            || !kinds.contains("forward_structure")
            || !kinds.contains("accuracy_oracle")
        {
            return Err(schema_error(
                "eligible sample lacks exact required forward/oracle coverage",
            ));
        }

        let actual = actual_paths(context, artifacts)?;
        if actual.is_empty()
            || actual
                .iter()
                .any(|path| !paths.contains(configuration(path)))
        {
            return Err(schema_error(
                "source lacks exact observed kernel/configuration coverage",
            ));
        }
    }

    let scope = object_of(get(sample, "scope")?)?;
    if eligible
        && is_backward_scope(scope)?
        && (!kinds.contains("vjp") || !kinds.contains("gradient_oracle"))
    {
        return Err(schema_error(
            "eligible backward sample lacks exact seeded VJP/oracle coverage",
        ));
    }

    Ok(())
}

fn is_backward_scope(scope: &JsonObject) -> Result<bool, ValidationError> {
    Ok(matches!(
        string(scope, "kind")?,
        "forward_backward" | "backward_only" | "retained_backward"
    ))
}

fn profile<'a>(manifest: &'a JsonObject, id: &str) -> Result<&'a JsonObject, ValidationError> {
    get(manifest, "profiles")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|profile| string(profile, "profile_id").ok() == Some(id))
        .ok_or_else(|| schema_error("source profile absent"))
}

fn index<'a>(
    records: &'a [JsonValue],
    key: &str,
    kind: Option<&str>,
) -> Result<HashMap<&'a str, &'a JsonValue>, ValidationError> {
    let mut index = HashMap::new();
    for record in records {
        let object = object_of(record)?;
        if let Some(kind) = kind {
            if string(object, "kind")? != kind {
                continue;
            }
            index.insert(string(payload(record)?, key)?, record);
        } else {
            index.insert(string(object, key)?, record);
        }
    }
    Ok(index)
}

fn configuration(path: &str) -> &str {
    path.rsplit_once('@')
        .filter(|(body, _)| body.contains('+'))
        .map_or(path, |(body, _)| body)
}

fn actual_paths(
    context: (&[JsonValue], &JsonObject),
    artifacts: &Artifacts,
) -> Result<Vec<String>, ValidationError> {
    let (records, sample) = context;
    let summary = payload(records.last().expect("summary"))?;
    let scope = object_of(get(sample, "scope")?)?;

    let comparison = get(summary, "performance_comparisons")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|comparison| {
            comparison.get("case_id") == sample.get("case_id")
                && comparison.get("scope_id") == scope.get("scope_id")
        })
        .ok_or_else(|| schema_error("sample lacks bound execution evidence"))?;

    let bytes = read_bounded(
        &artifacts.path(get(comparison, "evidence")?)?,
        16 * 1024 * 1024,
    )?;
    let body = std::str::from_utf8(&bytes).map_err(|_| schema_error("execution evidence UTF8"))?;

    let repeat = super::semantic::integer(sample, "process_repeat")?.to_string();
    let index = super::semantic::integer(sample, "sample_index")?.to_string();

    for line in body.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        if fields.len() == 16
            && fields[0] == string(sample, "case_id")?
            && fields[1] == string(scope, "scope_id")?
            && fields[2] == repeat
            && fields[3] == index
        {
            return Ok(fields[15]
                .split(',')
                .filter(|path| !path.is_empty())
                .map(str::to_string)
                .collect());
        }
    }

    Err(schema_error(
        "sample execution/configuration witness absent",
    ))
}

fn engine_identity(
    manifest: &JsonObject,
    artifacts: &Artifacts,
    role: &str,
) -> Result<String, ValidationError> {
    let engine = get(manifest, "engines")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|engine| string(engine, "role").ok() == Some(role))
        .ok_or_else(|| schema_error("source engine absent"))?;

    let artifact = get(engine, "executable")?;
    let object = object_of(artifact)?;

    if string(object, "format")? == "executable" {
        return Ok(string(object, "sha256")?.to_string());
    }

    let bytes = read_bounded(&artifacts.path(artifact)?, 16384)?;
    let body = std::str::from_utf8(&bytes).map_err(|_| schema_error("engine descriptor UTF8"))?;

    body.lines()
        .find_map(|line| line.strip_prefix("sha256="))
        .map(str::to_string)
        .ok_or_else(|| schema_error("engine identity missing"))
}
