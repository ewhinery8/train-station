//! Intake for fixtures exported by the existing workload row and native-conditioning owners.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use train_station::runtime::CpuThreading;

use super::census::Census;
use super::frozen::{LIMITS, staged};
use super::{PreflightRequest, io_error};
use crate::ml_workload::{MlpOptimizer, Request, Workload};
use crate::worker::stages::Stage;
use crate::worker::{
    CaseRequest, MessageKind, TimingScope, TimingTicket, decode_frame_with, file_sha256,
};
use crate::{Fixture, ValidationError};

const HEADER: &str = "definition_id\trow\tkind\tseed\tworkers\tframe\tsha256\treference_f32\treference_f32_sha256\treference_f64_shadow\treference_f64_sha256";

pub(super) fn resolve(
    request: &PreflightRequest,
    census: &mut Census,
) -> Result<(), ValidationError> {
    if let Some(cell) = census.exact_cell()
        && !cell.case_id.contains("workload-compositions-")
        && !cell.case_id.starts_with("workload-package-D-")
    {
        return Ok(());
    }
    let Some(directory) = request.workload_fixtures.as_deref() else {
        census.unresolved.insert("workload-compositions".into(), "exact row/data export is required: run ml_workloads::export_frozen_workload_requests_after_native_only_conditioning with TS_WORKLOAD_EXPORT in scratch, then pass --workload-fixtures; no regenerated substitute is accepted".into());
        return Ok(());
    };
    if census.is_catalog() {
        return catalog(directory, census);
    }
    let summary = summary(directory)?;
    sources(directory)?;
    let text = std::fs::read_to_string(directory.join("requests.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid("workload request manifest header differs"));
    }
    let mut names = BTreeMap::new();
    let mut kinds = BTreeSet::new();
    for line in lines {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != 11
            || fields[0] != "workload-compositions"
            || fields.iter().any(|field| field.is_empty())
        {
            return Err(invalid("incomplete workload request manifest row"));
        }
        let source = frame(directory, &fields)?;
        let ticket = source.timing().expect("checked workload lifecycle");
        let stage = Stage::new(
            source.attributes().to_vec(),
            Fixture::decode_with(source.fixture(), LIMITS)?,
            None,
        );
        for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
            let lifecycle =
                crate::worker::TimingTicket::new(scope, 1, ticket.workers()).with_tracking(0);
            let request = staged(
                (source.case_id().into(), source.operation_name()),
                stage.clone(),
                (CpuThreading::HelpersAllowed, lifecycle),
            )?;
            census.insert(&request, fields[0])?;
        }
        if !names
            .entry(fields[1].to_string())
            .or_insert_with(BTreeSet::new)
            .insert(ticket.workers())
        {
            return Err(invalid("duplicate workload row and worker cell"));
        }
        kinds.insert(fields[2].to_string());
    }
    let selected: usize = summary["selected_rows"]
        .parse()
        .map_err(|_| invalid("workload selected row count is malformed"))?;
    let total: usize = summary["default_rows"]
        .parse()
        .map_err(|_| invalid("workload default row count is malformed"))?;
    if names.len() != selected
        || names
            .values()
            .any(|workers| *workers != BTreeSet::from([1, 4]))
        || kinds.len().to_string() != summary["selected_kinds"]
    {
        return Err(invalid(
            "workload request rows, grants or kinds differ from export",
        ));
    }
    if total != selected || kinds.len() != 15 {
        census.unresolved.insert("workload-compositions".into(), format!("partial exact export: {selected}/{total} default rows and {}/15 workload kinds; full default export remains required", kinds.len()));
    }
    super::workload_lifecycle::resolve(directory, census)
}

fn catalog(directory: &Path, census: &mut Census) -> Result<(), ValidationError> {
    let summary = summary_metadata(directory)?;
    let text = std::fs::read_to_string(directory.join("requests.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid("workload request manifest header differs"));
    }
    let mut names = BTreeMap::<_, BTreeSet<_>>::new();
    let mut kinds = BTreeSet::new();
    for line in lines {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != 11
            || fields[0] != "workload-compositions"
            || fields.iter().any(|field| field.is_empty())
        {
            return Err(invalid("incomplete workload request manifest row"));
        }
        let workers = fields[4]
            .parse()
            .map_err(|_| invalid("invalid workload worker budget"))?;
        let seed = fields[3]
            .parse()
            .map_err(|_| invalid("invalid workload seed"))?;
        let id = case_id(fields[1], seed, workers);
        if !(101..=106).contains(&seed)
            || ![1, 4].contains(&workers)
            || !names
                .entry(fields[1].to_string())
                .or_default()
                .insert(workers)
        {
            return Err(invalid(
                "invalid or duplicate workload identity in manifest",
            ));
        }
        kinds.insert(fields[2]);
        for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
            // Only the canonical mlp_relu row derives the full-step control and trial.
            let attributes = if fields[1] == "mlp_relu" {
                super::frozen::words(&[19, 0, 0, 0, 0, 0, 0])
            } else {
                vec![]
            };
            let request = CaseRequest::new(
                &id,
                ("graph_probe", "1.0.0"),
                (attributes, b"TSPF".to_vec()),
            )
            .with_timing(TimingTicket::new(scope, 1, workers).with_tracking(0));
            census.insert(&request, fields[0])?;
        }
    }
    if names.len().to_string() != summary["selected_rows"]
        || kinds.len().to_string() != summary["selected_kinds"]
        || names.values().any(|workers| workers.len() != 2)
    {
        return Err(invalid(
            "workload metadata rows, grants or kinds differ from export",
        ));
    }
    if summary["default_rows"] != summary["selected_rows"] {
        census.unresolved.insert(
            "workload-compositions".into(),
            "partial workload fixture manifest; unexported identities are not inferred".into(),
        );
    }
    super::workload_lifecycle::catalog(directory, census)
}

fn case_id(row: &str, seed: u64, workers: u32) -> String {
    format!("workload-compositions-{row}-seed{seed}-w{workers}")
}

pub(super) fn frame(directory: &Path, fields: &[&str]) -> Result<CaseRequest, ValidationError> {
    let path = artifact(directory, fields[5], fields[6])?;
    let bytes = crate::report::bundle::read_bounded(&path, LIMITS.max_frame() as u64)?;
    let (kind, payload) = decode_frame_with(&bytes, LIMITS)?;
    if kind != MessageKind::Request {
        return Err(invalid("workload export frame kind differs"));
    }
    let request = CaseRequest::decode(payload, LIMITS)?;
    let workers = fields[4]
        .parse::<u32>()
        .map_err(|_| invalid("workload grant is malformed"))?;
    let seed = fields[3]
        .parse::<u64>()
        .map_err(|_| invalid("workload seed is malformed"))?;
    if !(101..=106).contains(&seed)
        || ![1, 4].contains(&workers)
        || request.case_id() != case_id(fields[1], seed, workers)
        || request.operation_name() != "graph_probe"
        || request.semantic_version() != "1.0.0"
        || request.seed().is_some()
        || request.force_path().is_some()
    {
        return Err(invalid("workload export request identity differs"));
    }
    let ticket = request
        .timing()
        .ok_or_else(|| invalid("workload export has no first-use lifecycle"))?;
    if ticket.scope() != TimingScope::ForwardCold
        || ticket.iterations() != 1
        || ticket.warmup() != 0
        || ticket.workers() != workers
        || ticket.tracking() != 0
    {
        return Err(invalid("workload export lifecycle differs"));
    }
    let Request::Run(spec) =
        Request::decode(&crate::contract::GraphWords::decode(request.attributes())?)?
    else {
        return Err(invalid(
            "workload export requires the complete update specification",
        ));
    };
    if workload_kind(&spec.workload) != fields[2] {
        return Err(invalid(
            "workload export kind differs from its encoded specification",
        ));
    }
    let reference32 = artifact(directory, fields[7], fields[8])?;
    let shadow64 = artifact(directory, fields[9], fields[10])?;
    if std::fs::metadata(reference32).map_err(io_error)?.len() != spec.pack_len() as u64 * 4
        || std::fs::metadata(shadow64).map_err(io_error)?.len() != spec.pack_len() as u64 * 8
    {
        return Err(invalid("workload native or F64 shadow packet is truncated"));
    }
    Ok(request)
}

pub(super) fn summary(directory: &Path) -> Result<BTreeMap<String, String>, ValidationError> {
    let fields = summary_metadata(directory)?;
    if file_sha256(Path::new(&fields["native_worker"]))? != fields["native_worker_sha256"] {
        return Err(invalid("workload conditioning native artifact changed"));
    }
    let exit = std::fs::read_to_string(directory.join("native-exit.tsv")).map_err(io_error)?;
    let lines = exit.lines().collect::<Vec<_>>();
    if lines.len() != 2
        || lines[0] != "pid\tcode"
        || !lines[1].split_once('\t').is_some_and(|(pid, code)| {
            pid.parse::<u32>().ok().is_some_and(|pid| pid > 0) && code == "0"
        })
    {
        return Err(invalid(
            "workload native conditioning did not finish naturally",
        ));
    }
    Ok(fields)
}

fn summary_metadata(directory: &Path) -> Result<BTreeMap<String, String>, ValidationError> {
    let text = std::fs::read_to_string(directory.join("summary.tsv")).map_err(io_error)?;
    let mut fields = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('\t') else {
            return Err(invalid("workload summary field is malformed"));
        };
        if fields.insert(key.to_string(), value.to_string()).is_some() {
            return Err(invalid("duplicate workload summary field"));
        }
    }
    if fields.len() != 6
        || fields.get("format").map(String::as_str) != Some("b3-workload-export-v1")
        || ![
            "default_rows",
            "selected_rows",
            "selected_kinds",
            "native_worker",
            "native_worker_sha256",
        ]
        .iter()
        .all(|name| fields.contains_key(*name))
    {
        return Err(invalid("workload summary schema differs"));
    }
    Ok(fields)
}

pub(super) fn sources(directory: &Path) -> Result<(), ValidationError> {
    let text = std::fs::read_to_string(directory.join("sources.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some("source\tsha256") {
        return Err(invalid("workload source identity header differs"));
    }
    let root = crate::support_ledger::workspace_root()
        .canonicalize()
        .map_err(io_error)?;
    let mut paths = BTreeSet::new();
    for line in lines {
        let Some((source, hash)) = line.split_once('\t') else {
            return Err(invalid("workload source identity is malformed"));
        };
        if !paths.insert(source)
            || !source.starts_with("crates/train-station-validation/")
            || !crate::report::bundle::resolve(&root, source)
                .is_ok_and(|path| file_sha256(&path).ok().as_deref() == Some(hash))
        {
            return Err(invalid(
                "workload generator or native conditioning source changed",
            ));
        }
    }
    if !paths.contains("crates/train-station-validation/tests/ml_workloads/export.rs")
        || !paths.contains("crates/train-station-validation/tests/ml_workloads/data.rs")
        || !paths.contains("crates/train-station-validation/tests/ml_workloads/rows/mod.rs")
    {
        return Err(invalid(
            "workload source inventory omitted its generator owners",
        ));
    }
    Ok(())
}

pub(super) fn artifact(
    directory: &Path,
    relative: &str,
    expected: &str,
) -> Result<std::path::PathBuf, ValidationError> {
    let path = crate::report::bundle::resolve(directory, relative)?;
    if file_sha256(&path)? != expected {
        return Err(invalid("workload export artifact hash differs"));
    }
    Ok(path)
}

fn workload_kind(workload: &Workload) -> &'static str {
    match workload {
        Workload::Lstm(_) => "Lstm",
        Workload::Gru(_) => "Gru",
        Workload::Rnn(_) => "Rnn",
        Workload::GroupNorm(_) => "GroupNorm",
        Workload::Embedding(_) => "Embedding",
        Workload::Bce(_) => "Bce",
        Workload::Kl(_) => "Kl",
        Workload::Regression(_) => "Regression",
        Workload::ClassLoss(_) => "ClassLoss",
        Workload::Cnn(_) => "Cnn",
        Workload::Norm(_) => "Norm",
        Workload::Transformer(_) => "Transformer",
        Workload::Mlp(mlp) => match mlp.settings {
            MlpOptimizer::AdamW(_) => "Mlp",
            MlpOptimizer::RmsProp(_) => "RmsProp",
            MlpOptimizer::Adagrad(_) => "Adagrad",
        },
    }
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;
