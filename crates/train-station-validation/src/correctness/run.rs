//! Controller orchestration for `validate --operation … --profile release-cpu`.

use std::path::PathBuf;

use super::{
    CheckKind, Ledger, LedgerRow, ObservedCheck, inconclusive_allowance, reconcile, shipping_ledger,
};
use crate::correctness::cases::{seed_cases_for, shipped_operations};
use crate::correctness::execute::{CheckRow, run_case};
use crate::correctness::report::{ReportProvenance, ReportWriter};
use crate::correctness::seed_shapes::{MATMUL_BENCHMARK, MATMUL_BENCHMARK_SHAPES};
use crate::worker::{BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings};
use crate::{ValidationError, ValidationErrorKind};

/// Which derivative orders a run covers: forward values, backward gradients, or both.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Pass {
    #[default]
    All,
    Forward,
    Backward,
}

impl Pass {
    /// Parses the `--pass` value.
    pub fn parse(text: &str) -> Result<Self, ValidationError> {
        match text {
            "all" => Ok(Self::All),
            "forward" => Ok(Self::Forward),
            "backward" => Ok(Self::Backward),
            _ => Err(ValidationError::parse(
                "--pass must be all, forward or backward",
            )),
        }
    }

    const fn covers(self, derivative_order: u32) -> bool {
        match self {
            Self::All => true,
            Self::Forward => derivative_order == 0,
            Self::Backward => derivative_order >= 1,
        }
    }
}

/// Parsed `validate` CLI request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidateRequest {
    pub operation: String,
    pub profile: String,
    pub output: PathBuf,
    pub candidate: Option<PathBuf>,
    pub reference: Option<PathBuf>,
    pub all_dispatch_paths: bool,
    pub exhaustive: bool,
    pub pass: Pass,
}

/// Runs isolated candidate/reference comparison and writes a JSONL report.
pub fn run_validate_command(request: ValidateRequest) -> Result<(), ValidationError> {
    if request.profile != "release-cpu" {
        return Err(ValidationError::setup(
            "only --profile release-cpu is implemented",
        ));
    }

    let operations = operations(&request.operation)?;
    let ledger = validation_ledger(&operations, request.pass);
    let candidate_bin = request.candidate.clone().unwrap_or_else(default_candidate);

    let reference_bin = request
        .reference
        .clone()
        .or_else(|| std::env::var_os("TRAIN_STATION_REFERENCE").map(PathBuf::from))
        .or_else(default_reference);
    let oracle = reference_bin.as_ref().is_some_and(|path| path.exists());

    let mut writer = ReportWriter::create_with_ledger(
        request.output.clone(),
        "validate".to_string(),
        (
            ReportProvenance {
                profile_id: request.profile.clone(),
                candidate: candidate_bin.clone(),
                reference: reference_bin.clone(),
                oracle_complete: oracle,
            },
            ledger.rows(),
        ),
    )?;

    let certificates = super::certificates::CertificateAuthority::capture(&request.output)?;
    writer.write_manifest()?;

    if request.exhaustive {
        run_exhaustive(&request.output, &operations)?;
    }

    let mut candidate = spawn(&candidate_bin, WorkerRole::Candidate)?;

    let mut reference = if oracle {
        Some(spawn(
            reference_bin.as_ref().expect("oracle path"),
            WorkerRole::Reference,
        )?)
    } else {
        None
    };

    if let Some(worker) = &reference {
        crate::worker::reference_provenance::verify_loaded(worker, &request.output)?;
    }

    let required_rows: Vec<_> = ledger
        .required()
        .filter(|row| {
            selects_ledger_row(&operations, row) && request.pass.covers(row.derivative_order())
        })
        .collect();
    let mut observed = vec![Vec::new(); required_rows.len()];
    let mut blocking_checks = 0usize;

    for operation in operations {
        let cases = seed_cases_for(operation, request.all_dispatch_paths)?;
        for case in cases {
            if !request.pass.covers(case.derivative_order) {
                continue;
            }
            writer.write_case(&case)?;
            let results = run_case(
                (&mut candidate, &mut reference),
                &case,
                (oracle, Some(&certificates)),
            )?;
            blocking_checks += record_case_results(
                &mut writer,
                (&case, &results),
                (&required_rows, &mut observed),
            )?;
        }
    }

    finish_report(
        (writer, &request.output),
        (oracle, blocking_checks),
        (&required_rows, &observed),
    )
}

fn validation_ledger(operations: &[&str], pass: Pass) -> Ledger {
    if pass != Pass::All {
        // The verifier requires every declared obligation for a represented family, so a
        // single-pass run publishes only the obligations it covers.
        return Ledger::from_rows(
            shipping_ledger()
                .rows()
                .iter()
                .filter(|row| {
                    selects_ledger_row(operations, row) && pass.covers(row.derivative_order())
                })
                .cloned()
                .collect(),
        );
    }

    if operations == [MATMUL_BENCHMARK] {
        return Ledger::from_rows(super::shipping_linalg::matmul_benchmark_rows().collect());
    }

    let ledger = shipping_ledger();
    if operations.contains(&MATMUL_BENCHMARK) {
        // The verifier requires every declared obligation for a represented family.
        // Publish only the selected ledger when Matmul is a partial family.
        return Ledger::from_rows(
            ledger
                .rows()
                .iter()
                .filter(|row| selects_ledger_row(operations, row))
                .cloned()
                .collect(),
        );
    }

    ledger
}

fn selects_ledger_row(operations: &[&str], row: &LedgerRow) -> bool {
    operations.contains(&row.family())
        || (row.family() == "matmul"
            && operations.contains(&MATMUL_BENCHMARK)
            && MATMUL_BENCHMARK_SHAPES
                .iter()
                .any(|(scenario, _)| row.scenario() == *scenario))
}

/// Runs only the selected exhaustive forward gates and preserves their ISA evidence.
fn run_exhaustive(output: &std::path::Path, operations: &[&str]) -> Result<(), ValidationError> {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    for operation in operations {
        let family = match *operation {
            "square" => {
                let report = super::oracle::exhaustive_square(workers)?;
                write_exhaustive(output, &report)?;
                require_exhaustive(&report, 0)?;
                continue;
            }
            "sigmoid" => "sigmoid",
            "silu" => "silu",
            "gelu" => "gelu",
            "relu" => "relu",
            "leaky_relu" => "leaky_relu",
            "clamp" => "clamp",
            _ => continue,
        };
        let reports = super::oracle::exhaustive_forced(family, workers)?;
        for report in &reports {
            write_exhaustive(output, report)?;
        }

        for report in &reports {
            require_exhaustive(report, super::oracle::unary_limit(family))?;
        }
    }

    Ok(())
}

fn write_exhaustive(
    output: &std::path::Path,
    report: &super::oracle::ExhaustiveReport,
) -> Result<(), ValidationError> {
    let payload = super::oracle::exhaustive_json(report)?;
    let mut bytes = Vec::new();
    crate::report::write_json(&payload, &mut bytes)?;

    let name = if report.isa.is_empty() {
        format!("exhaustive_{}.json", report.operation())
    } else {
        format!("exhaustive_{}_{}.json", report.operation(), report.isa)
    };
    let path = output.join(name);

    std::fs::write(&path, &bytes)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))?;

    let mut stamped = report.clone();
    stamped.artifact_sha256 = crate::worker::file_sha256(&path)?;
    bytes.clear();
    crate::report::write_json(&super::oracle::exhaustive_json(&stamped)?, &mut bytes)?;

    std::fs::write(&path, &bytes)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))?;

    Ok(())
}

fn require_exhaustive(
    report: &super::oracle::ExhaustiveReport,
    limit: u32,
) -> Result<(), ValidationError> {
    if !report.complete()
        || report.tested_count() != 1u64 << 32
        || report.max_ulp() > limit
        || report.unresolved_oracle != 0
        || report.class_failures != 0
        || report.bitwise_mismatch_count != 0
        || report.inplace_mismatch_count != 0
    {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("exhaustive forward gate failed: {report:?}"),
        ));
    }

    Ok(())
}

/// Folds one case's executor rows into the ledger observations and the report; returns how
/// many rows are uncertified failures.
fn record_case_results(
    writer: &mut ReportWriter,
    executed: (&super::cases::SeedCase, &[CheckRow]),
    ledger: (&[&super::LedgerRow], &mut [Vec<ObservedCheck>]),
) -> Result<usize, ValidationError> {
    let (case, results) = executed;
    let (required_rows, observed) = ledger;

    let blocking_checks = results
        .iter()
        .filter(|row| row.status == super::CheckStatus::Fail && row.certified.is_none())
        .count();

    for (requirement, observations) in required_rows.iter().zip(&mut *observed) {
        for result in results {
            if matches_row(requirement, case, result.kind) {
                observations.push(ObservedCheck {
                    kind: result.kind,
                    status: result.status,
                    certified: result
                        .certified
                        .as_ref()
                        .map(super::certificates::CertifiedNativeError::acceptance),
                    allowance: inconclusive_allowance(result.status, result.reason.as_deref()),
                });
            }
        }
    }

    for row in results {
        let check_id = format!(
            "{}-{}-{}",
            case.case_id,
            case.force_path
                .as_ref()
                .map(|(name, _)| name.as_str())
                .unwrap_or(case.path.as_str()),
            row.kind.as_str()
        );

        writer.write_result(super::report::ResultWrite {
            case_id: &case.case_id,
            check_id: &check_id,
            kind: row.kind,
            status: row.status,
            reason: row.reason.as_deref(),
            comparison: row.comparison.as_ref(),
            paths: &row.paths,
            policy: super::value_policy(&case.family),
            evidence: &row.evidence,
            accuracy: row.accuracy.as_ref(),
            certified: row.certified.as_ref(),
        })?;
    }

    Ok(blocking_checks)
}

/// Reconciles coverage, writes the summary and validates the finished report file.
fn finish_report(
    destination: (ReportWriter, &std::path::Path),
    run: (bool, usize),
    ledger: (&[&super::LedgerRow], &[Vec<ObservedCheck>]),
) -> Result<(), ValidationError> {
    let (mut writer, output) = destination;
    let (oracle, blocking_checks) = run;
    let (required_rows, observed) = ledger;

    let coverage = reconcile(required_rows, observed)?;
    let evidence = super::evidence::verify_artifacts(output);
    let complete = evidence.is_ok() && coverage.pending() == 0;
    let accepted =
        oracle && complete && blocking_checks == 0 && coverage.validated_supported_domain();

    let reason = if !oracle {
        "reference oracle unavailable"
    } else if let Err(error) = &evidence {
        error.message()
    } else if blocking_checks != 0 {
        "executed correctness checks failed"
    } else if coverage.validated_supported_domain() {
        "required supported-domain checks passed"
    } else {
        "required supported-domain checks incomplete or failed"
    };

    writer.write_summary(coverage, ((complete, accepted), reason))?;

    if complete {
        writer.finish()?;
    } else {
        drop(writer);
    }

    crate::report::input::validate_file(&output.join(if complete {
        "report.jsonl"
    } else {
        "report.incomplete.jsonl"
    }))?;

    if !oracle {
        return Ok(());
    }

    if !accepted {
        return Err(ValidationError::new(ValidationErrorKind::Setup, reason));
    }

    Ok(())
}

fn matches_row(row: &super::LedgerRow, case: &super::cases::SeedCase, kind: CheckKind) -> bool {
    if row.family() != case.family || !row.checks().contains(&kind) {
        return false;
    }

    if !case
        .obligation_ids
        .iter()
        .any(|id| id.split('/').nth(1) == Some(row.dtype()))
    {
        return false;
    }

    let path = case
        .force_path
        .as_ref()
        .map(|(name, _)| name.as_str())
        .unwrap_or(case.path.as_str());

    if row.path() != path {
        return false;
    }

    if row.scenario() == "automatic" {
        return kind == CheckKind::Dispatch && case.force_path.is_none();
    }

    if row.scenario() != case.scenario {
        return false;
    }

    match kind {
        CheckKind::Vjp
        | CheckKind::GradientState
        | CheckKind::FiniteDifference
        | CheckKind::GradientOracle => row.derivative_order() == 1,
        CheckKind::CanonicalInvariance => {
            row.derivative_order() == case.derivative_order
                || (row.derivative_order() == 0
                    && case.derivative_order == 1
                    && case.checks.contains(&kind)
                    && case.obligation_ids.iter().any(|id| id == row.id()))
        }
        CheckKind::HigherOrder | CheckKind::AnalyticIdentity => {
            row.derivative_order() == case.derivative_order
        }
        CheckKind::Dispatch => {
            row.derivative_order() == case.derivative_order && case.checks.contains(&kind)
        }
        CheckKind::ForwardStructure | CheckKind::ForwardValues | CheckKind::AccuracyOracle => {
            row.derivative_order() == 0
                || (row.derivative_order() == case.derivative_order && case.checks.contains(&kind))
        }
        _ => row.derivative_order() == 0,
    }
}

/// The comma-separated selectors and their typed families, in first-selected order.
fn operations(spec: &str) -> Result<Vec<&str>, ValidationError> {
    let mut selected = Vec::new();
    for selector in spec.split(',') {
        let name = selector.split('@').next().unwrap_or(selector);
        let mut families = base_operations(selector)?;

        if let Some(family) = super::cases::dtype_arg::family_of(name)
            && !families.contains(&family)
        {
            families.push(family);
        }

        for family in families {
            if !selected.contains(&family) {
                selected.push(family);
            }
        }
    }

    if selected.contains(&"matmul") {
        selected.retain(|family| *family != MATMUL_BENCHMARK);
    }

    Ok(selected)
}

fn base_operations(spec: &str) -> Result<Vec<&str>, ValidationError> {
    let name = spec.split('@').next().unwrap_or(spec);

    if name == "seed" {
        return Ok(shipped_operations().to_vec());
    }

    // Focused subsets keep their existing operation contracts in the report.
    if matches!(name, "pow_complex" | MATMUL_BENCHMARK) {
        return Ok(vec![name]);
    }

    if shipped_operations().contains(&name) {
        if matches!(
            name,
            "product"
                | "mean"
                | "matmul"
                | "bmm"
                | "linear"
                | "abs"
                | "neg"
                | "sign"
                | "square"
                | "relu"
                | "clamp"
                | "maximum"
                | "minimum"
                | "min"
                | "max"
                | "argmin"
                | "argmax"
                | "min_dim"
                | "max_dim"
                | "min_all"
                | "max_all"
        ) {
            return Ok(shipped_operations()
                .iter()
                .copied()
                .filter(|family| *family == name || family.strip_suffix("_int") == Some(name))
                .collect());
        }

        if matches!(name, "concatenate" | "stack" | "compact") {
            return Ok(shipped_operations()
                .iter()
                .copied()
                .filter(|family| *family == name || family.strip_suffix("_host") == Some(name))
                .collect());
        }

        if matches!(
            name,
            "cumsum"
                | "cumprod"
                | "var"
                | "std"
                | "norm"
                | "logsumexp"
                | "softmax"
                | "log_softmax"
                | "cross_entropy"
        ) {
            return Ok(shipped_operations()
                .iter()
                .copied()
                .filter(|family| {
                    *family == name
                        || super::cases_catalog::scan_base(family) == Some(name)
                        || (matches!(name, "cumsum" | "cumprod")
                            && family.strip_suffix("_int") == Some(name))
                        || (matches!(
                            name,
                            "var"
                                | "std"
                                | "norm"
                                | "logsumexp"
                                | "softmax"
                                | "log_softmax"
                                | "cross_entropy"
                        ) && family.strip_suffix("_f64") == Some(name))
                })
                .collect());
        }

        return Ok(vec![name]);
    }

    Err(ValidationError::setup(format!("unknown operation {spec}")))
}

fn default_candidate() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.parent()
                .map(|parent| parent.join("train-station-candidate"))
        })
        .unwrap_or_else(|| PathBuf::from("train-station-candidate"))
}

fn default_reference() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|path| {
        let sibling = path.parent()?.join("train-station-reference");
        sibling.exists().then_some(sibling)
    })
}

fn spawn(
    executable: &std::path::Path,
    role: WorkerRole,
) -> Result<IsolatedWorker, ValidationError> {
    let settings = WorkerSettings::DEFAULT.with_timeout_milliseconds(120_000);
    let config = WorkerConfiguration::new(role, BackendKind::Cpu, settings)?;
    let mut worker = IsolatedWorker::spawn(executable, config)?;
    worker.handshake(role)?;

    Ok(worker)
}

#[cfg(test)]
mod tests;
