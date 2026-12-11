//! Machine-readable support ledger (op x dtype x device x forward/VJP) and its summary.
//!
//! The ledger aggregates [`shipping_ledger`], cross-checks
//! it against the catalog, and checks the independent composition specification
//! in [`spec`]. `train-station-validate ledger` writes `docs/support-ledger/`.

mod check;
mod coverage;
mod facts;
mod grid;
mod operand_dtypes;
mod parity;
mod pretty;
mod render;
pub mod spec;
mod spec_rows;
mod summary;
#[cfg(test)]
mod tests;

use std::cell::OnceCell;
use std::io::Write;
use std::path::{Path, PathBuf};

pub use check::{Blocking, blocking};
pub use facts::{CatalogFacts, OperationFact};
pub use grid::{Grid, Mode, Status};
pub use parity::ParityFinding;
pub use render::document;

use crate::correctness::{LedgerRow, ObligationKind, shipping_ledger};
use crate::report::parse_json;
use crate::{ValidationError, ValidationErrorKind};
use check::{Context, RowResult, check_rows};
use spec::{COMPOSITION_ROWS, CompositionRow};

/// Schema version of `support-ledger.json`.
pub const SCHEMA_VERSION: &str = "2.0.0";

const JSON_FILE: &str = "support-ledger.json";
const SUMMARY_FILE: &str = "README.md";

/// Everything the document is built from.
#[derive(Clone, Debug)]
pub struct SupportLedger {
    pub(crate) facts: CatalogFacts,
    pub(crate) grid: Grid,
    pub(crate) rows: Vec<RowResult>,
    pub(crate) row_totals: RowTotals,
}

/// Ledger rows counted by obligation kind.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RowTotals {
    pub(crate) supported_domain: usize,
    pub(crate) workspace_divergence: usize,
    pub(crate) reference_gap: usize,
    pub(crate) future_gap: usize,
}

impl RowTotals {
    /// Every ledger row, whatever its kind.
    pub(crate) fn total(self) -> usize {
        self.supported_domain + self.workspace_divergence + self.reference_gap + self.future_gap
    }
}

impl SupportLedger {
    /// Aggregates `ledger_rows`, cross-checks `facts` and checks `specification` against
    /// files under `root`.
    pub fn assemble(
        ledger_rows: &[LedgerRow],
        facts: CatalogFacts,
        (specification, root): (&[CompositionRow], &Path),
    ) -> Self {
        let grid = Grid::build(ledger_rows, &facts);
        let rows = check_rows(
            specification,
            Context {
                grid: &grid,
                facts: &facts,
                root,
            },
        );

        let mut row_totals = RowTotals::default();
        for row in ledger_rows {
            match row.kind() {
                ObligationKind::SupportedDomain => row_totals.supported_domain += 1,
                ObligationKind::WorkspaceDivergence => row_totals.workspace_divergence += 1,
                ObligationKind::ReferenceGap => row_totals.reference_gap += 1,
                ObligationKind::FutureGap => row_totals.future_gap += 1,
            }
        }

        Self {
            facts,
            grid,
            rows,
            row_totals,
        }
    }

    /// Blocking findings of required composition primitives.
    pub fn blocking(&self) -> Vec<Blocking> {
        blocking(&self.rows)
    }

    /// Cells that break the per-operation parity rule, and stale pending entries.
    pub fn parity_findings(&self) -> Vec<ParityFinding> {
        parity::findings(&self.grid, &self.facts)
    }

    /// Names of registered operations that nothing classifies.
    pub fn unclassified(&self) -> Vec<&str> {
        self.grid.unclassified()
    }

    /// Composition and per-operation classification are complete. This does not execute
    /// seed witnesses or certify a validation run's numerical or state checks.
    pub fn is_complete(&self) -> bool {
        self.blocking().is_empty()
            && self.parity_findings().is_empty()
            && self.unclassified().is_empty()
            && self.facts.dtypes().iter().all(|name| {
                spec::DTYPE_TIERS
                    .iter()
                    .any(|tier| tier.name == name.as_str())
            })
    }
}

/// The two generated files.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rendered {
    pub json: String,
    pub summary: String,
}

/// Renders the JSON document, then the summary from the parsed JSON.
///
/// # Errors
///
/// A registered operation or catalog dtype that nothing classifies stops generation and
/// `--check`: classify it in [`spec`] before the ledger can be written.
pub fn render(ledger: &SupportLedger) -> Result<Rendered, ValidationError> {
    let unclassified = ledger.unclassified();
    let unknown_dtypes: Vec<&str> = ledger
        .facts
        .dtypes()
        .iter()
        .map(String::as_str)
        .filter(|name| spec::DTYPE_TIERS.iter().all(|tier| tier.name != *name))
        .collect();

    if !unclassified.is_empty() || !unknown_dtypes.is_empty() {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!(
                "unclassified operations [{}] and dtypes [{}]: add ledger rows, an \
                 INTERNAL_OPERATIONS entry or a DTYPE_TIERS entry in support_ledger/spec.rs",
                unclassified.join(", "),
                unknown_dtypes.join(", ")
            ),
        ));
    }

    let json = pretty::pretty(&document(ledger)?)?;
    let summary = summary::render(&parse_json(json.as_bytes())?);
    Ok(Rendered { json, summary })
}

/// Repository root: the validation crate sits at `crates/train-station-validation`.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Default output directory.
pub fn default_directory() -> PathBuf {
    workspace_root().join("docs/support-ledger")
}

struct Request {
    output: PathBuf,
    check: bool,
    require_complete: bool,
}

fn parse(args: &[String]) -> Result<Request, ValidationError> {
    let parse_error =
        |message: &'static str| ValidationError::new(ValidationErrorKind::Parse, message);

    let mut request = Request {
        output: default_directory(),
        check: false,
        require_complete: false,
    };
    let mut items = args.iter();
    while let Some(flag) = items.next() {
        match flag.as_str() {
            "--check" => request.check = true,
            "--require-complete" => request.require_complete = true,
            "--output" => {
                request.output = items
                    .next()
                    .ok_or_else(|| parse_error("--output needs a directory"))?
                    .into();
            }
            _ => return Err(parse_error("unknown ledger flag")),
        }
    }

    Ok(request)
}

fn io_error(path: &Path, error: std::io::Error) -> ValidationError {
    ValidationError::new(
        ValidationErrorKind::Codec,
        format!("{}: {error}", path.display()),
    )
}

/// `train-station-validate ledger [--output DIR] [--check] [--require-complete]`.
pub fn run_command(args: &[String]) -> Result<(), ValidationError> {
    let request = parse(args)?;
    let facts = CatalogFacts::from_default_runtime()?;

    // Absent operand seeds can block the command before building the full corpus.
    let shipping = OnceCell::new();
    let rows = || shipping.get_or_init(shipping_ledger).rows();

    if request.require_complete {
        operand_dtypes::require_coverage(rows, &facts)?;
        coverage::require_seed_coverage(rows())?;
    }

    let ledger = SupportLedger::assemble(rows(), facts, (COMPOSITION_ROWS, &workspace_root()));

    let rendered = render(&ledger)?;
    let files = [
        (request.output.join(JSON_FILE), &rendered.json),
        (request.output.join(SUMMARY_FILE), &rendered.summary),
    ];

    if request.check {
        for (path, expected) in &files {
            let actual = std::fs::read_to_string(path).map_err(|error| io_error(path, error))?;

            if actual != **expected {
                return Err(ValidationError::new(
                    ValidationErrorKind::Setup,
                    format!("{} differs from the generated ledger", path.display()),
                ));
            }
        }
    } else {
        std::fs::create_dir_all(&request.output)
            .map_err(|error| io_error(&request.output, error))?;

        for (path, content) in &files {
            std::fs::write(path, content).map_err(|error| io_error(path, error))?;
        }
    }

    report(&ledger);

    if request.require_complete && !ledger.is_complete() {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "the support ledger has blocking or parity findings or unclassified operations",
        ));
    }
    Ok(())
}

fn report(ledger: &SupportLedger) {
    let mut out = std::io::stdout().lock();
    let findings = ledger.blocking();
    let parity = ledger.parity_findings();

    let _ = writeln!(
        out,
        "support ledger: {} blocking findings, {} parity findings, {} unclassified operations",
        findings.len(),
        parity.len(),
        ledger.unclassified().len()
    );

    for finding in findings {
        let _ = writeln!(
            out,
            "blocking: row {} {} {} {}: {}",
            finding.row,
            finding.primitive,
            finding.dtype.unwrap_or("-"),
            finding.mode.map_or("-", Mode::as_str),
            finding.reason
        );
    }

    for finding in parity {
        let _ = writeln!(
            out,
            "parity: {} {} {}: {}",
            finding.operation,
            finding.dtype.as_deref().unwrap_or("-"),
            finding.mode.map_or("-", Mode::as_str),
            finding.reason
        );
    }
}
