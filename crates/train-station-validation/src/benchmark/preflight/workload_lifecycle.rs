//! Work and memory lifecycle intake for the exported ML workload rows.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use train_station::runtime::CpuThreading;

use super::census::Census;
use super::frozen::{LIMITS, staged};
use super::{invalid, io_error, workloads};
use crate::ml_workload::{Precision, Request, Scope, Workload, WorkloadSpec, words_to_bytes};
use crate::worker::stages::Stage;
use crate::worker::{
    CaseRequest, MessageKind, RunKind, TimingScope, TimingTicket, decode_frame_with,
};
use crate::{Fixture, ValidationError};

const HEADER: &str = "definition_id\trow\tkind\tseed\tworkers\tscope\treset\tlifecycle\tframe\tsha256\treference_f32\treference_f32_sha256\treference_f64_shadow\treference_f64_shadow_sha256";
const MEMORY: &str = "warmup8;calls128;baseline-rss;repeat40;growth-cap8388608";
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Cell {
    row: String,
    scope: String,
    reset: String,
    lifecycle: String,
    workers: u32,
}

#[derive(Debug)]
struct Conditioned {
    request: CaseRequest,
    kind: String,
    seed: String,
}

pub(super) fn resolve(directory: &Path, census: &mut Census) -> Result<(), ValidationError> {
    let summary = summary(
        &std::fs::read_to_string(directory.join("lifecycle-summary.tsv")).map_err(io_error)?,
    )?;
    let sources = std::fs::read_to_string(directory.join("sources.tsv")).map_err(io_error)?;
    if !sources.lines().skip(1).any(|line| {
        line.split_once('\t').is_some_and(|(name, _)| {
            name == "crates/train-station-validation/tests/ml_workloads/lifecycle_export.rs"
        })
    }) {
        return Err(invalid(
            "workload lifecycle source inventory omitted its exporter",
        ));
    }
    let ordinary = ordinary(directory)?;
    let selected: BTreeSet<_> = ordinary.keys().map(|(row, _)| row.clone()).collect();
    if selected.len() != summary.0 {
        return Err(invalid(
            "workload lifecycle selected count differs from the conditioned source rows",
        ));
    }
    let text =
        std::fs::read_to_string(directory.join("lifecycle-requests.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid(
            "workload lifecycle request manifest header differs",
        ));
    }
    let mut cells = BTreeSet::new();
    for line in lines {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != 14
            || fields[0] != "workload-package-D"
            || fields.iter().any(|field| field.is_empty())
        {
            return Err(invalid("incomplete workload lifecycle manifest row"));
        }
        let workers = fields[4]
            .parse::<u32>()
            .map_err(|_| invalid("workload lifecycle workers are malformed"))?;
        let Some(source) = ordinary.get(&(fields[1].into(), workers)) else {
            return Err(invalid(
                "workload lifecycle has no matching conditioned row and worker cell",
            ));
        };
        if fields[2] != source.kind || fields[3] != source.seed {
            return Err(invalid(
                "workload lifecycle kind or seed differs from conditioned row",
            ));
        }
        let path = workloads::artifact(directory, fields[8], fields[9])?;
        let bytes = crate::report::bundle::read_bounded(&path, LIMITS.max_frame() as u64)?;
        let (kind, payload) = decode_frame_with(&bytes, LIMITS)?;
        if kind != MessageKind::Request {
            return Err(invalid("workload lifecycle frame kind differs"));
        }
        let request = CaseRequest::decode(payload, LIMITS)?;
        let ticket = lifecycle(&request, &fields)?;
        let (spec, scope) = bind(&request, &source.request, &fields)?;
        for (file, hash, width) in [(fields[10], fields[11], 4), (fields[12], fields[13], 8)] {
            let path = workloads::artifact(directory, file, hash)?;
            if std::fs::metadata(path).map_err(io_error)?.len()
                != spec.scope_len(scope) as u64 * width
            {
                return Err(invalid(
                    "workload lifecycle native or shadow packet is truncated",
                ));
            }
        }
        let cell = Cell {
            row: fields[1].into(),
            scope: fields[5].into(),
            reset: fields[6].into(),
            lifecycle: fields[7].into(),
            workers,
        };
        if !cells.insert(cell) {
            return Err(invalid("duplicate workload lifecycle cell"));
        }
        let request = staged(
            (request.case_id().into(), "graph_probe"),
            Stage::new(
                request.attributes().to_vec(),
                Fixture::decode_with(request.fixture(), LIMITS)?,
                None,
            ),
            (CpuThreading::HelpersAllowed, ticket),
        )?;
        census.insert(&request, "workload-package-D")?;
    }
    if cells.len() != summary.1 || cells != expected_cells(&selected) {
        return Err(invalid(
            "workload lifecycle omitted or substituted a scope, reset, lifecycle or worker cell",
        ));
    }
    if selected.len() != 19 {
        census.unresolved.insert("workload-package-D".into(), format!("partial conditioned workload lifecycle export: {}/19 frozen rows; full row export remains required", selected.len()));
    }
    census.dispositions.insert("workload-package-D-memory-v1".into(), "owning prepared warm request: warmup8 and128 calls; the RSS baseline and forty-block growth-cap8388608 experiment remain with ml_workloads::timing::complete_update_live_workers_have_bounded_post_run_retention; a generic completed smoke does not prove RSS retention and no timing is collected here".into());
    Ok(())
}

pub(super) fn catalog(directory: &Path, census: &mut Census) -> Result<(), ValidationError> {
    let (selected, expected) = summary(
        &std::fs::read_to_string(directory.join("lifecycle-summary.tsv")).map_err(io_error)?,
    )?;
    let text =
        std::fs::read_to_string(directory.join("lifecycle-requests.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid(
            "workload lifecycle request manifest header differs",
        ));
    }
    let mut ids = BTreeSet::new();
    for line in lines {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != 14
            || fields[0] != "workload-package-D"
            || fields.iter().any(|field| field.is_empty())
        {
            return Err(invalid("incomplete workload lifecycle manifest row"));
        }
        let (id, ticket) = identity(&fields)?;
        if !ids.insert(id.clone()) {
            return Err(invalid("duplicate workload lifecycle identity in manifest"));
        }
        let request =
            CaseRequest::new(id, ("graph_probe", "1.0.0"), (vec![], vec![])).with_timing(ticket);
        census.insert(&request, fields[0])?;
    }
    if ids.len() != expected {
        return Err(invalid(
            "workload lifecycle manifest cell count differs from summary",
        ));
    }
    if selected != 19 {
        census.unresolved.insert(
            "workload-package-D".into(),
            "partial workload lifecycle fixture manifest; unexported identities are not inferred"
                .into(),
        );
    }
    Ok(())
}

fn selected(name: &str) -> bool {
    matches!(name, "mlp_gelu" | "mlp_accumulate_unequal")
        || name.starts_with("cnn_")
        || name.starts_with("transformer_")
}

fn ordinary(directory: &Path) -> Result<BTreeMap<(String, u32), Conditioned>, ValidationError> {
    let text = std::fs::read_to_string(directory.join("requests.tsv")).map_err(io_error)?;
    let mut result = BTreeMap::new();
    for line in text.lines().skip(1) {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields.len() != 11 {
            return Err(invalid("conditioned workload manifest row differs"));
        }
        if !selected(fields[1]) {
            continue;
        }
        let request = workloads::frame(directory, &fields)?;
        let workers = request
            .timing()
            .expect("conditioned source lifecycle")
            .workers();
        let value = Conditioned {
            request,
            kind: fields[2].to_string(),
            seed: fields[3].to_string(),
        };
        if result
            .insert((fields[1].to_string(), workers), value)
            .is_some()
        {
            return Err(invalid(
                "duplicate conditioned workload lifecycle source cell",
            ));
        }
    }
    Ok(result)
}

fn summary(text: &str) -> Result<(usize, usize), ValidationError> {
    let mut fields = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('\t') else {
            return Err(invalid("workload lifecycle summary field is malformed"));
        };
        if fields.insert(key, value).is_some() {
            return Err(invalid("duplicate workload lifecycle summary field"));
        }
    }
    if fields.len() != 5
        || fields.get("format") != Some(&"b3-package-d-export-v1")
        || fields.get("frozen_rows") != Some(&"19")
        || fields.get("memory_lifecycle") != Some(&MEMORY)
    {
        return Err(invalid(
            "workload lifecycle summary schema or frozen memory lifecycle differs",
        ));
    }
    let count = |name| {
        fields
            .get(name)
            .and_then(|value| value.parse::<usize>().ok())
            .ok_or_else(|| invalid("workload lifecycle summary count is malformed"))
    };
    let selected = count("selected_rows")?;
    let requests = count("requests")?;
    if selected > 19 || (selected == 19 && requests != 142) {
        return Err(invalid(
            "workload lifecycle frozen row or full lifecycle cell count differs",
        ));
    }
    Ok((selected, requests))
}

fn lifecycle(request: &CaseRequest, fields: &[&str]) -> Result<TimingTicket, ValidationError> {
    let (id, expected) = identity(fields)?;
    if request.case_id() != id
        || request.operation_name() != "graph_probe"
        || request.semantic_version() != "1.0.0"
        || request.run_kind() != RunKind::Forward
        || request.seed().is_some()
        || request.force_path().is_some()
        || request.timing() != Some(expected)
    {
        return Err(invalid(
            "workload lifecycle request identity or immutable lifecycle differs",
        ));
    }
    Ok(expected)
}

fn identity(fields: &[&str]) -> Result<(String, TimingTicket), ValidationError> {
    let workers = fields[4]
        .parse::<u32>()
        .map_err(|_| invalid("workload lifecycle workers are malformed"))?;
    let seed = fields[3]
        .parse::<u64>()
        .map_err(|_| invalid("workload lifecycle seed is malformed"))?;
    let outer = match fields[7] {
        "forward-cold" => TimingScope::ForwardCold,
        "forward-warm" | "memory-v1" => TimingScope::ForwardWarm,
        _ => return Err(invalid("unknown workload lifecycle")),
    };
    let expected = TimingTicket::new(
        outer,
        if fields[7] == "memory-v1" { 128 } else { 4 },
        workers,
    )
    .with_tracking(0)
    .with_warmup(8);
    if ![1, 4].contains(&workers) || !(101..=106).contains(&seed) {
        return Err(invalid(
            "workload lifecycle request identity or immutable lifecycle differs",
        ));
    }
    Ok((
        format!(
            "workload-package-D-{}-{}-{}-{}-seed{seed}-w{workers}",
            fields[1], fields[5], fields[6], fields[7]
        ),
        expected,
    ))
}

fn bind(
    request: &CaseRequest,
    source: &CaseRequest,
    fields: &[&str],
) -> Result<(Box<WorkloadSpec>, Scope), ValidationError> {
    let Request::Run(mut spec) =
        Request::decode(&crate::contract::GraphWords::decode(source.attributes())?)?
    else {
        return Err(invalid(
            "workload lifecycle source is not a complete conditioned workload",
        ));
    };
    if spec.steps != 4 || spec.precision != Precision::F32 || request.fixture() != source.fixture()
    {
        return Err(invalid(
            "workload lifecycle changed the conditioned fixture, precision or four-update specification",
        ));
    }
    let scope = match fields[5] {
        "update" => Scope::Update,
        "forward" => Scope::Forward,
        "forward-backward" => Scope::ForwardBackward,
        _ => return Err(invalid("unknown workload lifecycle inner scope")),
    };
    let accumulate = match fields[6] {
        "clear" => false,
        "accumulate" => true,
        _ => return Err(invalid("unknown workload lifecycle gradient reset")),
    };
    match &mut spec.workload {
        Workload::Mlp(mlp)
            if matches!(fields[1], "mlp_gelu" | "mlp_accumulate_unequal") && fields[2] == "Mlp" =>
        {
            mlp.skip_zero_grad = accumulate
        }
        Workload::Cnn(_)
            if fields[1].starts_with("cnn_")
                && fields[2] == "Cnn"
                && !accumulate
                && scope == Scope::Update => {}
        Workload::Transformer(_)
            if fields[1].starts_with("transformer_")
                && fields[2] == "Transformer"
                && !accumulate
                && scope == Scope::Update => {}
        _ => {
            return Err(invalid(
                "workload lifecycle family, scope or gradient reset is unsupported",
            ));
        }
    }
    if (scope != Scope::Update && (accumulate || fields[7] == "memory-v1"))
        || request.attributes() != words_to_bytes(&spec.to_scoped_words(scope)?)
    {
        return Err(invalid(
            "workload lifecycle scope/reset attributes differ from conditioned source",
        ));
    }
    Ok((spec, scope))
}

fn expected_cells(names: &BTreeSet<String>) -> BTreeSet<Cell> {
    let mut cells = BTreeSet::new();
    for name in names {
        let mlp = matches!(name.as_str(), "mlp_gelu" | "mlp_accumulate_unequal");
        for reset in if mlp {
            &["clear", "accumulate"][..]
        } else {
            &["clear"][..]
        } {
            for scope in if mlp && *reset == "clear" {
                &["update", "forward", "forward-backward"][..]
            } else {
                &["update"][..]
            } {
                for lifecycle in if *scope == "update" {
                    &["forward-cold", "forward-warm", "memory-v1"][..]
                } else {
                    &["forward-cold", "forward-warm"][..]
                } {
                    for workers in [1, 4] {
                        cells.insert(Cell {
                            row: name.clone(),
                            scope: (*scope).into(),
                            reset: (*reset).into(),
                            lifecycle: (*lifecycle).into(),
                            workers,
                        });
                    }
                }
            }
        }
    }
    cells
}

#[cfg(test)]
mod tests;
