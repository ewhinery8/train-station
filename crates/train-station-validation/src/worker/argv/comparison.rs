//! Frozen comparisons retain explicit comparator identity and reuse preflight input parsing.

use std::collections::HashSet;
use std::path::PathBuf;

use crate::ValidationError;
use crate::benchmark::preflight::{CatalogRequest, Comparator, ComparisonRequest, ExactCell};

pub(in crate::worker) fn parse_compare<I, S>(args: I) -> Result<ComparisonRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut preflight = Vec::new();
    let mut comparator = None;
    let mut validated_run = None;
    let mut profile = "release-cpu".to_string();
    let mut repeats = 5;
    let mut blocks = 10;
    let mut check = false;
    let mut quick = false;
    let mut case_id = None;
    let mut scope = None;
    let mut workers = None;
    let mut scopes_selected = false;
    let mut seen = HashSet::new();
    let mut items = args.into_iter();
    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        if matches!(
            flag,
            "--check"
                | "--quick"
                | "--comparator"
                | "--validated-run"
                | "--profile"
                | "--repeats"
                | "--blocks"
                | "--case-id"
                | "--scope"
                | "--workers"
        ) && !seen.insert(flag.to_string())
        {
            return Err(ValidationError::parse("duplicate compare flag"));
        }
        match flag {
            "--check" => check = true,
            "--quick" => quick = true,
            "--comparator" => {
                comparator = Some(match super::string_arg(&mut items)?.as_str() {
                    "native" => Comparator::Native,
                    "python" => Comparator::Python,
                    _ => {
                        return Err(ValidationError::parse(
                            "compare --comparator must be native or python",
                        ));
                    }
                });
            }
            "--validated-run" => {
                validated_run = Some(PathBuf::from(super::string_arg(&mut items)?))
            }
            "--profile" => profile = super::string_arg(&mut items)?,
            "--repeats" => repeats = super::count_arg(&mut items)?,
            "--blocks" => blocks = super::count_arg(&mut items)?,
            "--case-id" => case_id = Some(super::string_arg(&mut items)?),
            "--scope" => scope = Some(super::string_arg(&mut items)?),
            "--workers" => workers = Some(worker_budget(&super::string_arg(&mut items)?)?),
            _ => {
                scopes_selected |= flag == "--scopes";
                preflight.push(flag.to_string());
                if flag != "--execute" {
                    preflight.push(super::string_arg(&mut items)?);
                }
            }
        }
    }
    if !check && validated_run.is_none() {
        return Err(ValidationError::parse(
            "compare requires --validated-run unless --check",
        ));
    }
    if quick && !scopes_selected {
        return Err(ValidationError::parse(
            "compare --quick requires explicit --scopes",
        ));
    }
    let exact = match (case_id, scope, workers) {
        (None, None, None) => None,
        (Some(case_id), Some(scope), Some(workers)) if !scopes_selected && !scope.contains(',') => {
            let scopes = crate::benchmark::parse_scopes(&scope)?;
            let [scope_value] = scopes.as_slice() else {
                return Err(ValidationError::parse(
                    "exact comparison requires one --scope",
                ));
            };
            preflight.extend(["--scopes".into(), scope]);
            Some(ExactCell {
                case_id,
                scope: *scope_value,
                workers,
            })
        }
        _ => {
            return Err(ValidationError::parse(
                "exact comparison requires --case-id, one --scope and --workers together, without --scopes",
            ));
        }
    };
    let request = ComparisonRequest {
        preflight: super::parse_preflight(preflight)?,
        comparator: comparator
            .ok_or_else(|| ValidationError::parse("compare requires --comparator"))?,
        validated_run,
        profile,
        repeats,
        blocks,
        check,
        quick,
        exact,
    };
    request.validate_selection()?;
    Ok(request)
}

pub(in crate::worker) fn parse_catalog<I, S>(args: I) -> Result<CatalogRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut request = CatalogRequest {
        matrices: Vec::new(),
        workload_fixtures: None,
        prefixes: Vec::new(),
        scopes: Vec::new(),
        workers: None,
        backend: None,
    };
    let mut seen = HashSet::new();
    let mut items = args.into_iter();
    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        if flag != "--matrix" && !seen.insert(flag.to_string()) {
            return Err(ValidationError::parse("duplicate bench-list flag"));
        }
        let value = super::string_arg(&mut items)?;
        match flag {
            "--matrix" => request.matrices.push(value.into()),
            "--workload-fixtures" => request.workload_fixtures = Some(value.into()),
            "--cases" => request.prefixes = super::case_prefixes(&value)?,
            "--scopes" => request.scopes = crate::benchmark::parse_scopes(&value)?,
            "--workers" => request.workers = Some(worker_budget(&value)?),
            "--backend" if matches!(value.as_str(), "cpu" | "cuda:0") => {
                request.backend = Some(value)
            }
            "--backend" => {
                return Err(ValidationError::parse(
                    "bench-list --backend must be cpu or cuda:0",
                ));
            }
            _ => return Err(ValidationError::parse("unknown bench-list flag")),
        }
    }
    if request.matrices.is_empty() {
        request.matrices = super::default_benchmark_matrices();
    }
    if !seen.contains("--scopes") {
        request.scopes = crate::benchmark::preflight::ALL_SCOPES.to_vec();
    }
    Ok(request)
}

fn worker_budget(text: &str) -> Result<u32, ValidationError> {
    text.parse().map_err(|_| {
        ValidationError::parse("--workers must be an unsigned integer (0 is automatic)")
    })
}

#[cfg(test)]
mod tests;
