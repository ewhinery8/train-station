//! The per-operation PyTorch parity rule of the support ledger.
//!
//! For every registered operation, every dtype of the registry and the forward pass (and the
//! VJP where PyTorch differentiates), the CPU cell is `supported`, a recorded divergence, a
//! reference gap, `hardware-deferred`, or a pair LibTorch 2.14 refuses (the probe tables in
//! `contract::libtorch_gaps` and `contract::libtorch_refusals`). Any other cell blocks
//! `--require-complete`.

use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::support_ledger::facts::{CatalogFacts, OperationFact};
use crate::support_ledger::grid::{Entry, EntryKind, Grid, Mode, Status};
use crate::support_ledger::spec::{NO_ATEN_COUNTERPART, NO_VJP_CELLS};

/// One cell that breaks the parity rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParityFinding {
    pub operation: String,
    pub dtype: Option<String>,
    pub mode: Option<Mode>,
    pub reason: String,
}

/// Cells that break the rule.
pub fn findings(grid: &Grid, facts: &CatalogFacts) -> Vec<ParityFinding> {
    let mut found = Vec::new();

    for entry in grid.entries.values() {
        let Some(fact) = facts.operation(&entry.name) else {
            continue;
        };
        if entry.kind != EntryKind::Operation || NO_ATEN_COUNTERPART.contains(&fact.name.as_str()) {
            continue;
        }

        found.extend(open_cells(entry, fact, facts.dtypes()).into_iter().map(
            |(dtype, mode, status)| ParityFinding {
                operation: entry.name.clone(),
                dtype: Some(dtype.to_string()),
                mode: Some(mode),
                reason: format!("cell is {} and LibTorch answers it", status.as_str()),
            },
        ));
    }

    found
}

/// Cells LibTorch answers that the ledger does not show as supported or recorded.
fn open_cells<'a>(
    entry: &Entry,
    fact: &OperationFact,
    dtypes: &'a [String],
) -> Vec<(&'a str, Mode, Status)> {
    let mut open = Vec::new();

    for dtype in dtypes {
        for mode in [Mode::Forward, Mode::Vjp] {
            if !is_required(fact, dtype, mode) {
                continue;
            }

            let status = entry.cpu(dtype, mode);
            let is_recorded = matches!(
                status,
                Status::Supported
                    | Status::WorkspaceDivergence
                    | Status::ReferenceGap
                    | Status::HardwareDeferred
            );
            if !is_recorded {
                open.push((dtype.as_str(), mode, status));
            }
        }
    }

    open
}

/// Whether the rule asks for this cell: LibTorch answers it, and a VJP exists to answer.
fn is_required(fact: &OperationFact, dtype: &str, mode: Mode) -> bool {
    let is_backward = mode == Mode::Vjp;
    if libtorch_refuses(&fact.name, dtype, is_backward) {
        return false;
    }
    if !is_backward {
        return true;
    }

    let is_refused_recording = NO_VJP_CELLS
        .iter()
        .any(|(name, dtypes)| *name == fact.name && dtypes.contains(&dtype));

    fact.derivative_edges && !is_refused_recording
}
