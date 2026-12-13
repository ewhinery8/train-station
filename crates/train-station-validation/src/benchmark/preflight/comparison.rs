//! Frozen-matrix comparison uses the existing timing collector and statistical owners.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use train_station::runtime::HardwareProfile;

use super::census::{Census, digest};
use super::frozen::LIMITS;
use super::matrix::Matrix;
use super::selection::{self, ExactCell};
use super::{PreflightRequest, create_output, invalid, io_error, path_error};
use crate::ValidationError;
use crate::benchmark::eligibility::SourceRun;
use crate::benchmark::probe::ProbeReport;
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::{BenchmarkRequest, Budget, TimingJob, eligibility, probe, timing};
use crate::worker::{CandidateRegistry, CaseRequest, RunKind, TimingScope};

/// Separately identified baseline; a Python worker is never labeled LibTorch.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Comparator {
    Native,
    Python,
}

impl Comparator {
    #[inline]
    pub const fn engine_id(self) -> &'static str {
        match self {
            Self::Native => "libtorch",
            Self::Python => "pytorch-python-eager",
        }
    }
}

/// Full or explicitly diagnostic comparison, optionally limited to untimed admission.
#[derive(Clone)]
pub struct ComparisonRequest {
    pub preflight: PreflightRequest,
    pub comparator: Comparator,
    pub validated_run: Option<PathBuf>,
    pub profile: String,
    pub repeats: u32,
    pub blocks: u32,
    pub check: bool,
    pub quick: bool,
    pub exact: Option<ExactCell>,
}

impl ComparisonRequest {
    pub(crate) fn validate_selection(&self) -> Result<(), ValidationError> {
        if let Some(exact) = &self.exact
            && (self.quick
                || !self.preflight.cases.is_empty()
                || self.preflight.scopes != [exact.scope]
                || exact.case_id.trim().is_empty()
                || exact
                    .case_id
                    .contains(['*', '?', '[', ']', '\r', '\n', '\t']))
        {
            return Err(ValidationError::parse(
                "exact comparison requires a literal --case-id, one --scope and --workers; it cannot be combined with --quick, --cases or --scopes",
            ));
        }
        if self.quick
            && (self.preflight.cases.is_empty()
                || self.preflight.cases.iter().any(|prefix| {
                    prefix.trim().is_empty() || prefix.contains(['*', '?', '[', ']'])
                }))
        {
            return Err(ValidationError::parse(
                "compare --quick requires explicit nonempty literal --cases prefixes (no wildcards)",
            ));
        }
        if self.quick && self.preflight.scopes.is_empty() {
            return Err(ValidationError::parse(
                "compare --quick requires at least one timing scope",
            ));
        }
        Ok(())
    }

    #[inline]
    pub(super) const fn diagnostic(&self) -> bool {
        self.quick || self.exact.is_some()
    }

    fn quick_progress(&self, message: std::fmt::Arguments<'_>) {
        if self.diagnostic() {
            let mode = if self.quick { "--quick" } else { "--case-id" };
            let _ = writeln!(std::io::stderr().lock(), "compare {mode}: {message}");
        }
    }
}

pub(in crate::benchmark) struct Pairing {
    pub(in crate::benchmark) comparator: Comparator,
    pub(in crate::benchmark) candidate: PathBuf,
    pub(in crate::benchmark) reference: PathBuf,
    pub(in crate::benchmark) python: PathBuf,
    pub(in crate::benchmark) adapter: PathBuf,
    pub(in crate::benchmark) output: PathBuf,
}

pub(super) struct Collector {
    request: ComparisonRequest,
    budget: Budget,
    source: Option<SourceRun>,
    probe: Option<ProbeReport>,
    registry: CandidateRegistry,
    index: BufWriter<std::fs::File>,
    admissions: Option<super::admission::Admissions>,
    failures: Vec<String>,
    selected: usize,
    completed_blocks: usize,
}

/// Runs admission before any probe or clock, then streams the same frozen producers.
pub fn compare(request: ComparisonRequest) -> Result<(), ValidationError> {
    request.validate_selection()?;
    if request.preflight.execute {
        return Err(invalid(
            "compare uses --check for untimed admission; --execute belongs to preflight",
        ));
    }
    if std::env::var_os("TS_BENCH_CASES").is_some() {
        return Err(invalid(
            "compare uses explicit --cases; inherited TS_BENCH_CASES would hide frozen rows",
        ));
    }
    if request.exact.is_some() {
        return selection::compare_exact(request);
    }
    request.verify_reference()?;
    let output = request.preflight.output.clone();
    create_output(&output)?;
    let matrix = Matrix::read(&request.preflight.matrices)?;
    if matrix.definitions.len() != super::DEFINITION_COUNT {
        return Err(invalid(
            "comparison requires the complete benchmark catalog",
        ));
    }
    let hardware = HardwareProfile::detect();
    let mut checked = request.clone();
    checked.check = true;
    checked.preflight.output = output.join("dispatch");
    std::fs::create_dir(&checked.preflight.output)
        .map_err(|error| path_error(&checked.preflight.output, error))?;
    let mut census = Census::new(&checked.preflight);
    checked.quick_progress(format_args!("checking frozen role and timing admission"));
    if checked.quick {
        census.restrict_to(&checked.preflight);
    }
    census.comparison = Some(Collector::new(checked.clone(), &hardware)?);
    let mut census =
        super::resolve::resolve_into((&checked.preflight, &matrix), &hardware, census)?;
    census.finish_admission();
    super::write::publish((&checked.preflight, &matrix), &census, &hardware)?;
    census
        .comparison
        .take()
        .expect("comparison owner survives enumeration")
        .finish(&census)?;
    if request.check {
        return Ok(());
    }
    let mut request = request;
    request.preflight.output = output.join("timings");
    std::fs::create_dir(&request.preflight.output)
        .map_err(|error| path_error(&request.preflight.output, error))?;
    let specification = request.preflight.clone();
    let mut census = Census::default();
    if request.quick {
        census.restrict_to(&specification);
    }
    census.comparison = Some(Collector::new(request, &hardware)?);
    let mut census = super::resolve::resolve_into((&specification, &matrix), &hardware, census)?;
    census
        .comparison
        .take()
        .expect("comparison owner survives enumeration")
        .finish(&census)
}

impl ComparisonRequest {
    pub(super) fn verify_reference(&self) -> Result<(), ValidationError> {
        if !self.check
            && self.comparator == Comparator::Native
            && let Some(source) = &self.validated_run
            && !eligibility::reference_sha_matches(source, &self.preflight.reference)
        {
            return Err(invalid(
                "native comparison reference executable does not match the validated run",
            ));
        }
        Ok(())
    }
}

impl Collector {
    pub(super) fn new(
        request: ComparisonRequest,
        hardware: &HardwareProfile,
    ) -> Result<Self, ValidationError> {
        let source = if request.check {
            None
        } else {
            request.quick_progress(format_args!("verifying the certified validation bundle"));
            Some(eligibility::load(
                request
                    .validated_run
                    .as_deref()
                    .ok_or_else(|| invalid("compare requires --validated-run unless --check"))?,
                &request.profile,
                &request.preflight.candidate,
            )?)
        };
        let budget = Budget::resolve(&BenchmarkRequest {
            validated_run: request.validated_run.clone().unwrap_or_default(),
            profile: request.profile.clone(),
            scopes: request.preflight.scopes.clone(),
            output: request.preflight.output.clone(),
            repeats: Some(request.repeats),
            blocks: Some(request.blocks),
            smoke: false,
        });
        let admissions = if request.check {
            let mut specification = request.preflight.clone();
            specification.output = specification.output.join("timing-admission");
            std::fs::create_dir(&specification.output)
                .map_err(|error| path_error(&specification.output, error))?;
            Some(super::admission::Admissions::new(&specification)?)
        } else {
            None
        };
        let probe = (!request.check).then(|| {
            request.quick_progress(format_args!("calibrating the measurement host"));
            probe::calibrate(hardware)
        });
        let mut index = BufWriter::new(
            std::fs::File::create(request.preflight.output.join("comparison.tsv"))
                .map_err(io_error)?,
        );
        writeln!(index, "case_id\tscope\tworkers\tselected\treference_engine\tdescriptor_sha256\ttimed_request_sha256\tinvocation_request_sha256\tstatus\tblocks\toutput").map_err(io_error)?;
        Ok(Self {
            request,
            budget,
            source,
            probe,
            registry: CandidateRegistry::seed()?,
            index,
            admissions,
            failures: Vec::new(),
            selected: 0,
            completed_blocks: 0,
        })
    }

    pub(super) fn record(&mut self, original: &CaseRequest) -> Result<(), ValidationError> {
        if let Err(error) = self.record_inner(original) {
            self.failures
                .push(format!("{}: {error}", original.case_id()));
            writeln!(
                self.index,
                "{}\terror\t{}",
                original.case_id(),
                error.to_string().replace(['\n', '\t'], " ")
            )
            .map_err(io_error)?;
        }
        Ok(())
    }

    fn record_inner(&mut self, original: &CaseRequest) -> Result<(), ValidationError> {
        let ticket = original
            .timing()
            .ok_or_else(|| invalid("comparison row has no lifecycle ticket"))?;
        let selected = self.request.diagnostic()
            || (self.request.preflight.scopes.contains(&ticket.scope())
                && Census::matches_prefix(original.case_id(), &self.request.preflight.cases));
        if !selected && !self.request.check {
            return Ok(());
        }
        let item = work_item(
            original,
            &self.registry,
            !self.request.check || self.request.diagnostic(),
        )?;
        let timed = timing::request(&item, (1, self.budget.warmup(), ticket.owners()));
        let invocation = crate::benchmark::timing::frozen::invocation_request(&timed)?;
        if let Some(admissions) = &mut self.admissions {
            admissions.admit(&invocation)?;
        }
        let invocation_identity = digest(&invocation.encode(LIMITS)?);
        let outer = digest(&original.encode(LIMITS)?);
        let identity = digest(&timed.encode(LIMITS)?);
        self.selected += usize::from(selected);
        let directory = self.request.preflight.output.join("cases").join(&outer);
        let mut blocks = 0;
        if !self.request.check {
            self.request.quick_progress(format_args!(
                "timing {} ({}) against {}",
                original.case_id(),
                ticket.scope().as_str(),
                self.request.comparator.engine_id()
            ));
            std::fs::create_dir_all(&directory).map_err(io_error)?;
            std::fs::write(directory.join("descriptor.bin"), original.encode(LIMITS)?)
                .map_err(io_error)?;
            let pairing = Pairing {
                comparator: self.request.comparator,
                candidate: self.request.preflight.candidate.clone(),
                reference: self.request.preflight.reference.clone(),
                python: self.request.preflight.python.clone(),
                adapter: crate::support_ledger::workspace_root()
                    .join("crates/train-station-validation/python/reference.py"),
                output: directory.clone(),
            };
            let collected = timing::collect(TimingJob {
                candidate: &pairing.candidate,
                reference: Some(&pairing.reference),
                pairing: Some(&pairing),
                items: std::slice::from_ref(&item),
                budget: &self.budget,
                probe: self.probe.as_ref().expect("timing has a probe"),
                source: self.source.as_ref().expect("timing has validated evidence"),
                profile: &self.request.profile,
            });
            blocks = collected.rows.len();
            super::comparison_report::write(
                &directory,
                &collected.rows,
                (self.request.comparator, &self.budget, &outer),
            )?;
            if let Some(failure) = collected.failure {
                return Err(failure);
            }
            if collected.rows.iter().any(|row| row.status != "pass") {
                return Err(invalid(
                    "comparison retained failed or inconclusive blocks; see raw receipts",
                ));
            }
            self.completed_blocks += blocks;
        }
        writeln!(
            self.index,
            "{}\t{}\t{}\t{selected}\t{}\t{}\t{}\t{invocation_identity}\t{}\t{blocks}\t{}",
            original.case_id(),
            ticket.scope().as_str(),
            ticket.workers(),
            self.request.comparator.engine_id(),
            outer,
            identity,
            match (self.request.diagnostic(), self.request.check) {
                (true, true) => "diagnostic_untimed_ticket_checked",
                (true, false) => "diagnostic_collected_report_only",
                (false, true) => "untimed_ticket_checked",
                (false, false) => "collected_report_only",
            },
            directory.display()
        )
        .map_err(io_error)?;
        self.index.flush().map_err(io_error)
    }

    pub(super) fn finish(mut self, census: &Census) -> Result<(), ValidationError> {
        self.index.flush().map_err(io_error)?;
        if let Some(admissions) = self.admissions.take() {
            admissions.finish()?;
        }
        let summary = if self.request.diagnostic() {
            self.subset_summary()
        } else {
            format!(
                "format=b3-comparison-v1\nreference_engine={}\ntiming_collected={}\nselected_descriptors={}\ncompleted_blocks={}\nprocess_repeats={}\nblocks_per_repeat={}\ninterval=paired95-reference-over-candidate\nprofile={}\n",
                self.request.comparator.engine_id(),
                !self.request.check,
                self.selected,
                self.completed_blocks,
                self.request.repeats,
                self.request.blocks,
                self.request.profile
            )
        };
        std::fs::write(
            self.request.preflight.output.join("comparison-summary.txt"),
            summary,
        )
        .map_err(io_error)?;
        if self.selected == 0 {
            return Err(invalid("comparison selected zero descriptors"));
        }
        if self.request.exact.is_some() && self.selected != 1 {
            return Err(invalid("exact comparison requires one selected descriptor"));
        }
        if !self.failures.is_empty() {
            return Err(invalid(&format!(
                "comparison admission failed for {} descriptors; see comparison.tsv: {}",
                self.failures.len(),
                self.failures.join("; ")
            )));
        }
        if !census.unresolved.is_empty() {
            return Err(invalid(&format!(
                "comparison has unresolved producers: {:?}",
                census.unresolved
            )));
        }
        Ok(())
    }

    fn subset_summary(&self) -> String {
        let mut summary = format!(
            "format=b3-comparison-diagnostic-subset-v1\nrelease_census_complete=false\nrelease_performance_claim=false\nreference_engine={}\nselected_descriptors={}\ncompleted_blocks={}\nprofile={}\n",
            self.request.comparator.engine_id(),
            self.selected,
            self.completed_blocks,
            self.request.profile
        );
        if let Some(exact) = &self.request.exact {
            summary.push_str(&format!(
                "case_id={}\nscope={}\nrequested_workers={}\n",
                exact.case_id,
                exact.scope.as_str(),
                exact.workers
            ));
        }
        if self.request.check {
            summary.push_str("timing_collected=false\ncoverage=normalized role and ticket admission, including fixture preparation; no numerical validation or timing\n");
        } else {
            summary.push_str(&format!(
                "timing_requested=true\nrequested_process_repeats={}\nrequested_blocks_per_repeat={}\ninterval_protocol=paired95-reference-over-candidate\n",
                self.request.repeats, self.request.blocks
            ));
        }
        summary
    }
}

fn work_item(
    original: &CaseRequest,
    registry: &CandidateRegistry,
    normalize: bool,
) -> Result<WorkItem, ValidationError> {
    let outer = original
        .timing()
        .ok_or_else(|| invalid("frozen comparison requires a lifecycle"))?;
    let run_kind = if matches!(
        outer.scope(),
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    ) {
        RunKind::Vjp
    } else {
        RunKind::Forward
    };
    let prepared = if normalize {
        super::execute::prepare(original)?
    } else {
        original.clone()
    }
    .with_run_kind(run_kind);
    let ticket = prepared.timing().expect("prepared lifecycle");
    let frozen_shape_class = if crate::worker::stages::StageSet::is_envelope(prepared.fixture())
        && ticket.scope() != TimingScope::ProcessCold
    {
        let stages = crate::worker::stages::StageSet::decode(prepared.fixture(), ticket, LIMITS)?;
        stages.validate_request(&prepared)?;
        normalize.then(|| WorkItem::classify_frozen(prepared.operation_name(), &stages))
    } else {
        None
    };
    let operation = registry
        .contracts()
        .find(|contract| {
            contract.name() == original.operation_name()
                && contract.semantic_version() == original.semantic_version()
        })
        .map(|contract| contract.name())
        .ok_or_else(|| invalid("frozen comparison operation is not registered"))?;
    Ok(WorkItem {
        scope: outer.scope(),
        workers: outer.workers(),
        rank_a: outer.rank_a(),
        dims_a: outer.dims_a(),
        rank_b: outer.rank_b(),
        dims_b: outer.dims_b(),
        fanout: outer.owners(),
        tracking: outer.tracking(),
        pattern: outer.pattern(),
        exact: Some(prepared),
        frozen_shape_class,
        ..WorkItem::base(original.case_id().into(), operation, "frozen-descriptor")
    })
}

#[cfg(test)]
mod tests;
