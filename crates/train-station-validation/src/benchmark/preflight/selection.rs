//! Metadata inventory and the exact diagnostic selection boundary.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use train_station::runtime::HardwareProfile;

use super::census::Census;
use super::comparison::{Collector, ComparisonRequest};
use super::matrix::Matrix;
use super::{PreflightRequest, create_output, invalid, io_error, path_error, resolve, write};
use crate::ValidationError;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

/// One frozen descriptor, independent of the comparator used to measure it.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ExactCell {
    pub case_id: String,
    pub scope: TimingScope,
    pub workers: u32,
}

impl ExactCell {
    pub(super) fn matches(&self, case_id: &str, ticket: TimingTicket) -> bool {
        self.case_id == case_id && self.scope == ticket.scope() && self.workers == ticket.workers()
    }

    pub(super) fn may_derive_from(&self, case_id: &str, ticket: TimingTicket) -> bool {
        self.scope == ticket.scope()
            && self.workers == ticket.workers()
            && (self.case_id == case_id
                || self
                    .case_id
                    .strip_suffix(case_id)
                    .is_some_and(|prefix| prefix.ends_with('-')))
    }
}

/// Matrix and optional fixture inputs for a metadata-only listing.
pub struct CatalogRequest {
    pub matrices: Vec<PathBuf>,
    pub workload_fixtures: Option<PathBuf>,
    pub prefixes: Vec<String>,
    pub scopes: Vec<TimingScope>,
    pub workers: Option<u32>,
    pub backend: Option<String>,
}

pub fn list(request: CatalogRequest) -> Result<(), ValidationError> {
    if std::env::var_os("TS_BENCH_CASES").is_some() {
        return Err(invalid(
            "bench-list does not accept inherited TS_BENCH_CASES",
        ));
    }
    let inputs = PreflightRequest {
        execute: false,
        matrices: request.matrices,
        scopes: request.scopes,
        cases: request.prefixes,
        output: PathBuf::new(),
        candidate: PathBuf::new(),
        reference: PathBuf::new(),
        python: PathBuf::new(),
        wheel: PathBuf::new(),
        workload_fixtures: request.workload_fixtures,
    };
    let matrix = Matrix::read(&inputs.matrices)?;
    if matrix.definitions.len() != super::DEFINITION_COUNT {
        return Err(invalid(
            "bench-list requires the complete benchmark catalog",
        ));
    }
    let hardware = HardwareProfile::detect();
    let census = resolve::resolve_into((&inputs, &matrix), &hardware, Census::catalog())?;
    let mut output = BufWriter::new(std::io::stdout().lock());
    write::catalog(
        &mut output,
        &census,
        (&inputs, request.workers, request.backend.as_deref()),
    )?;
    output.flush().map_err(io_error)?;
    for (id, reason) in &census.unresolved {
        writeln!(std::io::stderr().lock(), "bench-list: {id}: {reason}").map_err(io_error)?;
    }
    if census
        .unresolved
        .keys()
        .any(|id| id.starts_with("resolver:") || id.starts_with("unfrozen:"))
    {
        return Err(invalid(
            "bench-list contains partial metadata from a failed producer",
        ));
    }
    Ok(())
}

pub(super) fn resolve_exact(
    inputs: (&PreflightRequest, &Matrix),
    hardware: &HardwareProfile,
    cell: &ExactCell,
) -> Result<(Census, CaseRequest), ValidationError> {
    let census = resolve::resolve_into(inputs, hardware, Census::exact(cell.clone()))?;
    census.take_exact(cell)
}

pub(super) fn compare_exact(mut request: ComparisonRequest) -> Result<(), ValidationError> {
    let matrix = Matrix::read(&request.preflight.matrices)?;
    if matrix.definitions.len() != super::DEFINITION_COUNT {
        return Err(invalid(
            "comparison requires the complete benchmark catalog",
        ));
    }
    let hardware = HardwareProfile::detect();
    let cell = request.exact.as_ref().expect("exact comparison");
    let (mut census, original) = resolve_exact((&request.preflight, &matrix), &hardware, cell)?;
    request.verify_reference()?;

    let output = request.preflight.output.clone();
    create_output(&output)?;
    let mut checked = request.clone();
    checked.check = true;
    checked.preflight.output = output.join("dispatch");
    std::fs::create_dir(&checked.preflight.output)
        .map_err(|error| path_error(&checked.preflight.output, error))?;
    let mut admission = Collector::new(checked.clone(), &hardware)?;
    admission.record(&original)?;
    census.admit_exact(&checked.preflight, &original)?;
    write::publish((&checked.preflight, &matrix), &census, &hardware)?;
    admission.finish(&census)?;
    let report = if request.check {
        checked.preflight.output.join("comparison.tsv")
    } else {
        request.preflight.output = output.join("timings");
        std::fs::create_dir(&request.preflight.output)
            .map_err(|error| path_error(&request.preflight.output, error))?;
        let report = request.preflight.output.join("comparison.tsv");
        let mut collector = Collector::new(request, &hardware)?;
        collector.record(&original)?;
        collector.finish(&census)?;
        report
    };
    writeln!(
        std::io::stdout().lock(),
        "Single-cell diagnostic report: {}",
        report.display()
    )
    .map_err(io_error)
}

#[cfg(test)]
mod tests;
