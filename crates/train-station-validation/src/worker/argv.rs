//! Argv parsing for the `train-station-validate` doctor, validate, benchmark, memory and replay
//! commands. Every parser takes the arguments after the command name.

mod comparison;
pub(super) use comparison::{parse_catalog, parse_compare};

use std::collections::HashMap;
use std::path::PathBuf;

use super::doctor::DoctorRequest;
use crate::ValidationError;
use crate::benchmark::memory::MemoryRequest;
use crate::report::replay::ReplayRequest;

pub(super) fn parse_doctor<I, S>(args: I) -> Result<DoctorRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut candidate = None;
    let mut reference = None;
    let mut artifact = None;
    let mut output = None;
    let mut items = args.into_iter();

    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        let value = items
            .next()
            .ok_or_else(|| ValidationError::parse("flag missing value"))?;

        match flag {
            "--candidate" => candidate = Some(PathBuf::from(value.as_ref())),
            "--reference" => reference = Some(PathBuf::from(value.as_ref())),
            "--reference-artifact" => artifact = Some(PathBuf::from(value.as_ref())),
            "--output" => output = Some(PathBuf::from(value.as_ref())),
            _ => return Err(ValidationError::parse("unknown doctor flag")),
        }
    }

    let candidate =
        candidate.ok_or_else(|| ValidationError::parse("doctor requires --candidate"))?;
    let output = output.ok_or_else(|| ValidationError::parse("doctor requires --output"))?;

    Ok(DoctorRequest::new(candidate, output)
        .with_reference(reference)
        .with_reference_artifact(artifact))
}

pub(super) fn parse_validate<I, S>(
    args: I,
) -> Result<crate::correctness::ValidateRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut operation = None;
    let mut profile = None;
    let mut output = None;
    let mut candidate = None;
    let mut reference = None;
    let mut all_dispatch_paths = false;
    let mut exhaustive = false;
    let mut pass = crate::correctness::Pass::All;
    let mut items = args.into_iter();

    while let Some(flag) = items.next() {
        match flag.as_ref() {
            "--pass" => pass = crate::correctness::Pass::parse(&string_arg(&mut items)?)?,
            "--all-dispatch-paths" => all_dispatch_paths = true,
            "--exhaustive" => exhaustive = true,
            "--operation" => operation = Some(string_arg(&mut items)?),
            "--profile" => profile = Some(string_arg(&mut items)?),
            "--output" => output = Some(path_arg(&mut items)?),
            "--candidate" => candidate = Some(path_arg(&mut items)?),
            "--reference" => reference = Some(path_arg(&mut items)?),
            _ => return Err(ValidationError::parse("unknown validate flag")),
        }
    }

    let operation =
        operation.ok_or_else(|| ValidationError::parse("validate requires --operation"))?;
    let profile = profile.ok_or_else(|| ValidationError::parse("validate requires --profile"))?;
    let output = output.ok_or_else(|| ValidationError::parse("validate requires --output"))?;

    Ok(crate::correctness::ValidateRequest {
        operation,
        profile,
        output,
        candidate,
        reference,
        all_dispatch_paths,
        exhaustive,
        pass,
    })
}

pub(super) fn parse_benchmark<I, S>(
    args: I,
) -> Result<crate::benchmark::BenchmarkRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut validated_run = None;
    let mut profile = None;
    let mut scopes = None;
    let mut output = None;
    let mut repeats = None;
    let mut blocks = None;
    let mut smoke = false;
    let mut items = args.into_iter();

    while let Some(flag) = items.next() {
        match flag.as_ref() {
            "--smoke" => smoke = true,
            "--validated-run" => validated_run = Some(path_arg(&mut items)?),
            "--profile" => profile = Some(string_arg(&mut items)?),
            "--scopes" => scopes = Some(string_arg(&mut items)?),
            "--output" => output = Some(path_arg(&mut items)?),
            "--repeats" => repeats = Some(count_arg(&mut items)?),
            "--blocks" => blocks = Some(count_arg(&mut items)?),
            "--memory" => {
                return Err(ValidationError::parse(
                    "memory arguments must use the memory command path",
                ));
            }
            _ => return Err(ValidationError::parse("unknown benchmark flag")),
        }
    }

    let validated_run = validated_run
        .ok_or_else(|| ValidationError::parse("benchmark requires --validated-run"))?;
    let profile = profile.ok_or_else(|| ValidationError::parse("benchmark requires --profile"))?;
    let scopes = scopes.ok_or_else(|| ValidationError::parse("benchmark requires --scopes"))?;
    let output = output.ok_or_else(|| ValidationError::parse("benchmark requires --output"))?;

    Ok(crate::benchmark::BenchmarkRequest {
        validated_run,
        profile,
        scopes: crate::benchmark::parse_scopes(&scopes)?,
        output,
        repeats,
        blocks,
        smoke,
    })
}

pub(super) fn parse_preflight<I, S>(
    args: I,
) -> Result<crate::benchmark::preflight::PreflightRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut matrices = Vec::new();
    let mut execute = false;
    let mut values = HashMap::new();
    let mut items = args.into_iter();

    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        if flag == "--execute" {
            if execute {
                return Err(ValidationError::parse("duplicate preflight --execute flag"));
            }
            execute = true;
            continue;
        }

        if ![
            "--matrix",
            "--candidate",
            "--reference",
            "--python",
            "--wheel",
            "--output",
            "--scopes",
            "--cases",
            "--workload-fixtures",
        ]
        .contains(&flag)
        {
            return Err(ValidationError::parse("unknown preflight flag"));
        }

        let value = string_arg(&mut items)?;
        if flag == "--matrix" {
            matrices.push(PathBuf::from(value));
        } else if values.insert(flag.to_string(), value).is_some() {
            return Err(ValidationError::parse("duplicate preflight flag"));
        }
    }

    if matrices.is_empty() {
        matrices = default_benchmark_matrices();
    }

    let required = |flag: &str| {
        values
            .get(flag)
            .map(PathBuf::from)
            .ok_or_else(|| ValidationError::parse(format!("preflight requires {flag}")))
    };

    let scopes = values.get("--scopes").map_or(
        "process_cold,forward_cold,forward_warm,forward_backward,backward_only,retained_backward",
        String::as_str,
    );

    let cases = match values.get("--cases") {
        Some(value) => case_prefixes(value)?,
        None => Vec::new(),
    };

    Ok(crate::benchmark::preflight::PreflightRequest {
        execute,
        candidate: required("--candidate")?,
        reference: required("--reference")?,
        python: required("--python")?,
        wheel: required("--wheel")?,
        output: required("--output")?,
        scopes: crate::benchmark::parse_scopes(scopes)?,
        matrices,
        cases,
        workload_fixtures: values.get("--workload-fixtures").map(PathBuf::from),
    })
}

fn default_benchmark_matrices() -> Vec<PathBuf> {
    vec![crate::benchmark::preflight::catalog_path()]
}

fn case_prefixes(value: &str) -> Result<Vec<String>, ValidationError> {
    let prefixes: Vec<_> = value
        .split(',')
        .map(str::trim)
        .filter(|prefix| !prefix.is_empty())
        .map(str::to_string)
        .collect();
    if prefixes.is_empty() {
        return Err(ValidationError::parse(
            "--cases must select at least one prefix",
        ));
    }
    Ok(prefixes)
}

pub(super) fn parse_memory<I, S>(args: I) -> Result<MemoryRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut request = MemoryRequest {
        output: PathBuf::new(),
        cases: vec![
            "tiny".into(),
            "packed".into(),
            "saved".into(),
            "retention".into(),
        ],
        policies: vec![
            "upstream".into(),
            "whole".into(),
            "scratch".into(),
            "fixed".into(),
        ],
        workers: 1,
        repeats: 1,
    };

    let mut items = args.into_iter();
    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        if flag == "--memory" {
            continue;
        }

        let value = items
            .next()
            .ok_or_else(|| ValidationError::parse("memory flag missing value"))?;
        let value = value.as_ref();

        match flag {
            "--output" => request.output = value.into(),
            "--cases" => request.cases = value.split(',').map(str::to_string).collect(),
            "--policies" => request.policies = value.split(',').map(str::to_string).collect(),
            "--workers" => {
                request.workers = value
                    .parse()
                    .map_err(|_| ValidationError::parse("invalid workers"))?
            }
            "--repeats" => {
                request.repeats = value
                    .parse()
                    .map_err(|_| ValidationError::parse("invalid repeats"))?
            }
            _ => return Err(ValidationError::parse("unknown memory flag")),
        }
    }

    if request.output.as_os_str().is_empty() {
        return Err(ValidationError::parse("memory requires --output"));
    }

    Ok(request)
}

pub(super) fn parse_replay<I, S>(args: I) -> Result<ReplayRequest, ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut values = HashMap::new();
    let mut minimize = false;
    let mut items = args.into_iter();

    while let Some(flag) = items.next() {
        let flag = flag.as_ref();
        if flag == "--minimize" {
            minimize = true;
            continue;
        }

        if ![
            "--run",
            "--case",
            "--check",
            "--candidate",
            "--reference",
            "--output",
        ]
        .contains(&flag)
        {
            return Err(ValidationError::parse("unknown replay flag"));
        }

        let value = items
            .next()
            .ok_or_else(|| ValidationError::parse("replay flag missing value"))?;
        if values
            .insert(flag.to_string(), value.as_ref().to_string())
            .is_some()
        {
            return Err(ValidationError::parse("duplicate replay flag"));
        }
    }

    let get = |key: &str| {
        values.get(key).ok_or_else(|| {
            ValidationError::parse(
                "replay requires run, case, check, candidate, reference and output",
            )
        })
    };

    Ok(ReplayRequest {
        run: get("--run")?.into(),
        case: get("--case")?.clone(),
        check: get("--check")?.clone(),
        candidate: get("--candidate")?.into(),
        reference: get("--reference")?.into(),
        output: get("--output")?.into(),
        minimize,
    })
}

fn string_arg<I, S>(items: &mut I) -> Result<String, ValidationError>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    items
        .next()
        .map(|value| value.as_ref().to_string())
        .ok_or_else(|| ValidationError::parse("flag missing value"))
}

fn path_arg<I, S>(items: &mut I) -> Result<PathBuf, ValidationError>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    string_arg(items).map(PathBuf::from)
}

fn count_arg<I, S>(items: &mut I) -> Result<u32, ValidationError>
where
    I: Iterator<Item = S>,
    S: AsRef<str>,
{
    let text = string_arg(items)?;
    text.parse::<u32>()
        .ok()
        .filter(|value| *value >= 1)
        .ok_or_else(|| ValidationError::parse("count must be a positive integer"))
}

#[cfg(test)]
mod tests;
