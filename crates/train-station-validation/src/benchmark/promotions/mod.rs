//! Frozen force-only promotion selectors. Protocol probes collect no clocks.

mod execute;
mod fixtures;
mod python;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::Path;

use crate::ValidationError;
use crate::worker::{CaseRequest, TimingScope};

use super::scopes::WorkItem;

const MATRIX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/catalog/promotions.tsv"
));

/// The immutable definition and its executable representative, before any measurement.
pub(super) struct Promotion {
    pub(super) definition: &'static str,
    pub(super) selector: &'static str,
    pub(super) dtype: &'static str,
    pub(super) kernel: &'static str,
    pub(super) configuration: &'static str,
    pub(super) workers: u32,
    pub(super) available: bool,
    pub(super) reference_gap: bool,
    pub(super) item: WorkItem,
}

pub(super) fn definitions() -> Result<Vec<Vec<&'static str>>, ValidationError> {
    let mut identifiers = BTreeSet::new();
    let rows: Vec<_> = MATRIX
        .lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect();

    if rows.len() != 54
        || rows.iter().any(|row| {
            row.len() != 18
                || row.iter().any(|value| value.is_empty())
                || !identifiers.insert(row[0])
        })
    {
        return Err(invalid(
            "promotions require 54 unique complete promotion definitions",
        ));
    }

    Ok(rows)
}

pub(super) fn tensor_items(scopes: &[TimingScope]) -> Result<Vec<Promotion>, ValidationError> {
    let mut items = Vec::new();

    for row in definitions()? {
        if row[0].starts_with("sha256-") {
            continue;
        }

        let selector = row[6].strip_prefix("reserved:").unwrap_or(row[6]);
        let kernel = row[2].split('@').next().expect("kernel identity");
        let configuration = row[3].split('@').next().expect("configuration identity");

        let workers = if configuration.contains("team4") {
            4
        } else if configuration.contains("team2") {
            2
        } else {
            1
        };

        for dtype in row[7].split(';').next().expect("dtype domain").split(',') {
            for &scope in scopes {
                // The representative VJP is the complex packed contraction; other
                // mechanisms retain their original row's seeded correctness evidence.
                if scope != TimingScope::ForwardWarm
                    && !(row[0].starts_with("complex-packed-")
                        && scope == TimingScope::ForwardBackward)
                {
                    continue;
                }
                let fixture = fixtures::request(&row, dtype, scope)?;
                let operation = fixtures::operation(&row);

                let mut item = WorkItem::base(
                    format!("{selector}-{dtype}-{}", scope.as_str()),
                    operation,
                    "promotion-smoke-v1",
                );
                item.scope = scope;
                item.workers = workers;
                item.tracking = if scope == TimingScope::ForwardBackward {
                    3
                } else {
                    0
                };
                fixtures::shapes(&mut item, &fixture)?;
                item.exact =
                    Some(fixture.with_force_schedule((kernel, "1.0.0"), (configuration, workers)));

                let available = available(kernel) && workers <= crate::worker::granted_workers(0);
                let base = operation.strip_suffix("_int").unwrap_or(operation);
                let reference_gap =
                    crate::contract::libtorch_refusals::libtorch_refuses(base, dtype, false);

                items.push(Promotion {
                    definition: row[0],
                    selector,
                    dtype,
                    kernel,
                    configuration,
                    workers,
                    available,
                    reference_gap,
                    item,
                });
            }
        }
    }

    let mut identifiers = BTreeSet::new();
    if items
        .iter()
        .any(|entry| !identifiers.insert(entry.item.case_id.clone()))
    {
        return Err(invalid("duplicate concrete promotion case"));
    }

    Ok(items)
}

fn available(kernel: &str) -> bool {
    let host = train_station::runtime::CpuFeatures::detect();
    if kernel.contains("avx512") {
        host.avx512f() && host.avx2() && host.fma()
    } else if kernel.contains("avx2") {
        host.avx2() && host.fma()
    } else if kernel.contains("sse") {
        host.sse2()
    } else {
        true
    }
}

pub(super) fn schedule(scopes: &[TimingScope]) -> Result<Vec<WorkItem>, ValidationError> {
    Ok(tensor_items(scopes)?
        .into_iter()
        .map(|entry| entry.item)
        .collect())
}

/// Untimed promotion dispatch/replay CLI; it collects no clocks.
pub fn run(arguments: &[String]) -> Result<(), ValidationError> {
    execute::run(arguments)
}

pub(super) fn plain_request(request: &CaseRequest) -> CaseRequest {
    let mut plain = CaseRequest::new(
        request.case_id(),
        (request.operation_name(), request.semantic_version()),
        (request.attributes().to_vec(), request.fixture().to_vec()),
    )
    .with_run_kind(request.run_kind());

    if let Some(seed) = request.seed() {
        plain = plain.with_seed(seed.clone());
    }

    plain
}

pub(super) fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), ValidationError> {
    std::fs::write(path, bytes).map_err(io_error)
}

pub(super) fn io_error(error: std::io::Error) -> ValidationError {
    ValidationError::process(error.to_string())
}

pub(super) fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}
