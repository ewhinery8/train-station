//! The machine-readable ledger: model to JSON value, and a deterministic pretty printer.

mod limitations;

use limitations::limitations;

use super::{SCHEMA_VERSION, SupportLedger};
use crate::ValidationError;
use crate::report::{JsonNumber, JsonValue};
use crate::support_ledger::ParityFinding;
use crate::support_ledger::check::{PrimitiveResult, RowResult, blocking};
use crate::support_ledger::grid::{EntryKind, Grid, Mode, Status};
use crate::support_ledger::spec::{DEVICE_TIERS, DTYPE_TIERS};

fn text(value: &str) -> JsonValue {
    JsonValue::String(value.to_string())
}

fn int(value: usize) -> Result<JsonValue, ValidationError> {
    Ok(JsonValue::Number(JsonNumber::integer(value as i64)?))
}

fn strings<'a>(values: impl IntoIterator<Item = &'a str>) -> JsonValue {
    JsonValue::Array(values.into_iter().map(text).collect())
}

fn object(fields: Vec<(&str, JsonValue)>) -> Result<JsonValue, ValidationError> {
    JsonValue::object(
        fields
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    )
}

/// Builds the complete ledger document.
pub fn document(ledger: &SupportLedger) -> Result<JsonValue, ValidationError> {
    let results = &ledger.rows;
    let findings = blocking(results);
    let parity = ledger.parity_findings();
    let unclassified = ledger.grid.unclassified();
    let complete = ledger.is_complete();

    object(vec![
        ("schema_version", text(SCHEMA_VERSION)),
        ("document", text("train-station support ledger")),
        ("generator", text("train-station-validate ledger")),
        ("absent_cell_status", text(Status::Unsupported.as_str())),
        ("statuses", statuses()?),
        (
            "release",
            release(complete, findings.len() + parity.len(), unclassified.len())?,
        ),
        ("dtypes", dtypes()?),
        ("unclassified_dtypes", unclassified_dtypes(ledger)),
        ("devices", devices(ledger)?),
        ("dtype_coverage", dtype_coverage(&ledger.grid)?),
        ("compositions", compositions(results)?),
        ("blocking", blocking_json(&findings)?),
        ("parity_findings", parity_json(&parity)?),
        (
            "unclassified_operations",
            strings(unclassified.iter().copied()),
        ),
        ("operations", operations(ledger)?),
        ("counts", counts(ledger)?),
        ("limitations", limitations()?),
    ])
}

fn statuses() -> Result<JsonValue, ValidationError> {
    let describe = |status: Status| match status {
        Status::Supported => (
            "supported, checked against LibTorch",
            "The validation catalog checks this cell against LibTorch. The ledger records the checks; `train-station-validate validate` runs them.",
        ),
        Status::WorkspaceDivergence => (
            "supported, differs from LibTorch by design",
            "Train Station deliberately differs from LibTorch here (see the limitations); the catalog checks it against an independent expectation instead.",
        ),
        Status::ReferenceGap => (
            "supported, no LibTorch reference",
            "LibTorch refuses this cell or lacks the dtype; the catalog checks Train Station against an independent reference.",
        ),
        Status::FutureGap => (
            "work remaining",
            "Implementation or validation work remains. A CPU cell that LibTorch supports fails the ledger check.",
        ),
        Status::HardwareDeferred => (
            "optional GPU provider, runs not recorded",
            "Implemented by the optional CUDA provider. The ledger records no GPU runs, so the cell is never counted as supported.",
        ),
        Status::DeclaredUnvalidated => (
            "accepted, not validated",
            "The operation accepts this dtype, but no validation case covers it.",
        ),
        Status::Unsupported => (
            "not supported",
            "Not supported. Absent cells have this status; a CPU cell that LibTorch supports fails the ledger check.",
        ),
    };

    Ok(JsonValue::Array(
        Status::ALL
            .iter()
            .map(|status| {
                let (label, meaning) = describe(*status);
                object(vec![
                    ("name", text(status.as_str())),
                    ("letter", text(&status.letter().to_string())),
                    ("label", text(label)),
                    ("meaning", text(meaning)),
                ])
            })
            .collect::<Result<_, _>>()?,
    ))
}

fn release(
    complete: bool,
    blocking: usize,
    unclassified: usize,
) -> Result<JsonValue, ValidationError> {
    object(vec![
        (
            "verdict",
            text(if complete { "complete" } else { "blocked" }),
        ),
        ("blocking_findings", int(blocking)?),
        ("unclassified_operations", int(unclassified)?),
    ])
}

fn dtypes() -> Result<JsonValue, ValidationError> {
    Ok(JsonValue::Array(
        DTYPE_TIERS
            .iter()
            .map(|tier| {
                object(vec![
                    ("name", text(tier.name)),
                    ("tier", text(tier_name(tier.required))),
                ])
            })
            .collect::<Result<_, _>>()?,
    ))
}

const fn tier_name(required: bool) -> &'static str {
    if required { "required" } else { "optional" }
}

fn unclassified_dtypes(ledger: &SupportLedger) -> JsonValue {
    strings(
        ledger
            .facts
            .dtypes()
            .iter()
            .map(String::as_str)
            .filter(|name| DTYPE_TIERS.iter().all(|tier| tier.name != *name)),
    )
}

fn devices(ledger: &SupportLedger) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for tier in DEVICE_TIERS {
        let (mut supported, mut deferred) = (0usize, 0usize);

        for entry in ledger.grid.entries.values() {
            for key in entry.cells.keys().filter(|key| key.1 == tier.name) {
                match entry.status(key) {
                    Status::Supported => supported += 1,
                    Status::HardwareDeferred => deferred += 1,
                    _ => {}
                }
            }
        }

        items.push(object(vec![
            ("name", text(tier.name)),
            ("tier", text(tier_name(tier.required))),
            (
                "in_core_catalog",
                JsonValue::Bool(
                    ledger
                        .facts
                        .devices()
                        .iter()
                        .any(|device| device == tier.name),
                ),
            ),
            ("supported_cells", int(supported)?),
            ("hardware_deferred_cells", int(deferred)?),
            ("statement", text(tier.statement)),
        ])?);
    }

    Ok(JsonValue::Array(items))
}

fn operation_entries(grid: &Grid) -> impl Iterator<Item = &super::grid::Entry> {
    grid.entries
        .values()
        .filter(|entry| entry.kind == EntryKind::Operation)
}

/// Per catalog dtype, in display order: CPU operations by status, forward and VJP.
fn dtype_coverage(grid: &Grid) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for tier in DTYPE_TIERS {
        let by_status = |mode: Mode| {
            JsonValue::object(
                Status::ALL
                    .iter()
                    .map(|status| {
                        let count = operation_entries(grid)
                            .filter(|entry| entry.cpu(tier.name, mode) == *status)
                            .count();
                        Ok((status.as_str().to_string(), int(count)?))
                    })
                    .collect::<Result<_, ValidationError>>()?,
            )
        };

        items.push(object(vec![
            ("dtype", text(tier.name)),
            ("forward", by_status(Mode::Forward)?),
            ("vjp", by_status(Mode::Vjp)?),
        ])?);
    }

    Ok(JsonValue::Array(items))
}

fn primitive_json(result: &PrimitiveResult) -> Result<JsonValue, ValidationError> {
    let primitive = &result.primitive;

    let status = match (result.failure.is_some(), primitive.required) {
        (false, true) => "satisfied",
        (true, true) => "blocking",
        (false, false) => "alternative-satisfied",
        (true, false) => "alternative-missing",
    };

    let needs = result
        .needs
        .iter()
        .map(|need| {
            object(vec![
                ("dtype", text(need.dtype)),
                ("mode", text(need.mode.as_str())),
                ("status", text(need.status.as_str())),
            ])
        })
        .collect::<Result<_, _>>()?;

    object(vec![
        ("name", text(primitive.name)),
        ("kind", text(primitive.kind.as_str())),
        ("required", JsonValue::Bool(primitive.required)),
        ("status", text(status)),
        ("needs", JsonValue::Array(needs)),
        ("evidence", strings(primitive.evidence.iter().copied())),
        ("note", text(primitive.note)),
        (
            "failure",
            result.failure.as_deref().map_or(JsonValue::Null, text),
        ),
    ])
}

fn compositions(results: &[RowResult]) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for result in results {
        let row = &result.row;

        let primitives = result
            .primitives
            .iter()
            .map(primitive_json)
            .collect::<Result<_, _>>()?;

        items.push(object(vec![
            ("row", int(row.number as usize)?),
            ("name", text(row.name)),
            (
                "status",
                text(if result.blocks() {
                    "blocking"
                } else {
                    "satisfied"
                }),
            ),
            (
                "required_tier",
                text("f32 cpu with bool masks and i64 indices"),
            ),
            ("recipes", strings(row.recipes.iter().copied())),
            ("tests", strings(row.tests.iter().copied())),
            (
                "missing_paths",
                strings(result.missing_paths.iter().copied()),
            ),
            ("primitives", JsonValue::Array(primitives)),
        ])?);
    }

    Ok(JsonValue::Array(items))
}

fn blocking_json(findings: &[super::check::Blocking]) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for finding in findings {
        items.push(object(vec![
            ("row", int(finding.row as usize)?),
            ("primitive", text(&finding.primitive)),
            ("dtype", finding.dtype.map_or(JsonValue::Null, text)),
            (
                "mode",
                finding
                    .mode
                    .map_or(JsonValue::Null, |mode| text(mode.as_str())),
            ),
            ("reason", text(&finding.reason)),
        ])?);
    }

    Ok(JsonValue::Array(items))
}

fn parity_json(findings: &[ParityFinding]) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for finding in findings {
        items.push(object(vec![
            ("operation", text(&finding.operation)),
            (
                "dtype",
                finding.dtype.as_deref().map_or(JsonValue::Null, text),
            ),
            (
                "mode",
                finding
                    .mode
                    .map_or(JsonValue::Null, |mode| text(mode.as_str())),
            ),
            ("reason", text(&finding.reason)),
        ])?);
    }

    Ok(JsonValue::Array(items))
}

fn operations(ledger: &SupportLedger) -> Result<JsonValue, ValidationError> {
    let mut items = Vec::new();

    for entry in ledger.grid.entries.values() {
        let fact = ledger.facts.operation(&entry.name);
        let mut fields = vec![
            ("name", text(&entry.name)),
            ("kind", text(entry.kind.as_str())),
            (
                "ledger_families",
                strings(entry.families.iter().map(String::as_str)),
            ),
        ];

        if let EntryKind::Internal { covered_by } = &entry.kind {
            fields.push(("covered_by", text(covered_by)));
        }

        if let Some(fact) = fact {
            let all = |declared: &Option<Vec<String>>, catalog: &[String]| {
                strings(
                    declared
                        .as_deref()
                        .unwrap_or(catalog)
                        .iter()
                        .map(String::as_str),
                )
            };

            fields.push(("version", text(&fact.version)));
            fields.push((
                "derivative_rule_registered",
                JsonValue::Bool(fact.derivative_rule),
            ));
            fields.push((
                "derivative_edges_recorded",
                JsonValue::Bool(fact.derivative_edges),
            ));
            fields.push(("declared_dtypes", all(&fact.dtypes, ledger.facts.dtypes())));
            fields.push((
                "declared_devices",
                all(&fact.devices, ledger.facts.devices()),
            ));
            fields.push(("kernels", int(fact.kernels)?));
        }

        let mut cells = Vec::new();
        for (key, counts) in &entry.cells {
            let rows: Vec<(String, JsonValue)> = counts
                .pairs()
                .into_iter()
                .filter(|(_, count)| *count > 0)
                .map(|(name, count)| Ok((name.to_string(), int(count as usize)?)))
                .collect::<Result<_, ValidationError>>()?;

            cells.push(object(vec![
                ("dtype", text(&key.0)),
                ("device", text(key.1)),
                ("mode", text(key.2.as_str())),
                ("status", text(entry.status(key).as_str())),
                ("rows", JsonValue::object(rows)?),
            ])?);
        }

        fields.push(("cells", JsonValue::Array(cells)));
        items.push(object(fields)?);
    }

    Ok(JsonValue::Array(items))
}

fn counts(ledger: &SupportLedger) -> Result<JsonValue, ValidationError> {
    let grid = &ledger.grid;
    let catalog_dtypes = ledger.facts.dtypes();
    let mut by_status = [0usize; 7];
    let mut explicit = 0usize;

    for entry in operation_entries(grid) {
        for key in entry.cells.keys() {
            if key.2 == Mode::HigherOrder || !catalog_dtypes.contains(&key.0) {
                continue;
            }

            explicit += 1;
            let status = entry.status(key);
            by_status[Status::ALL
                .iter()
                .position(|known| *known == status)
                .unwrap_or(0)] += 1;
        }
    }

    let operations = operation_entries(grid).count();
    let total = operations * catalog_dtypes.len() * DEVICE_TIERS.len() * 2;
    by_status[6] = total - explicit;

    let kinds = |kind: &str| {
        grid.entries
            .values()
            .filter(|entry| entry.kind.as_str() == kind)
            .count()
    };
    let by_status_json = JsonValue::object(
        Status::ALL
            .iter()
            .zip(by_status)
            .map(|(status, count)| Ok((status.as_str().to_string(), int(count)?)))
            .collect::<Result<_, ValidationError>>()?,
    )?;
    let rows = ledger.row_totals;

    object(vec![
        ("ledger_rows", int(rows.total())?),
        ("ledger_rows_supported_domain", int(rows.supported_domain)?),
        (
            "ledger_rows_workspace_divergence",
            int(rows.workspace_divergence)?,
        ),
        ("ledger_rows_reference_gap", int(rows.reference_gap)?),
        ("ledger_rows_future_gap", int(rows.future_gap)?),
        (
            "registered_operations",
            int(ledger.facts.operations().len())?,
        ),
        ("registered_kernels", int(ledger.facts.kernel_count())?),
        ("operation_entries", int(operations)?),
        ("internal_entries", int(kinds("internal"))?),
        ("ledger_only_entries", int(kinds("ledger_only"))?),
        ("unclassified_entries", int(kinds("unclassified"))?),
        ("operation_grid_cells", int(total)?),
        ("operation_grid_cells_by_status", by_status_json),
    ])
}
