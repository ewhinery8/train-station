//! Cross-check of the composition specification against the catalog and the grid.

use std::path::Path;

use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{EntryKind, Grid, Mode, Status};
use crate::support_ledger::spec::{CompositionRow, Primitive, PrimitiveKind};

/// One checked requirement of a primitive.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NeedResult {
    pub dtype: &'static str,
    pub mode: Mode,
    pub status: Status,
}

/// One checked primitive. `failure` is `Some` when something it requires is missing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimitiveResult {
    pub primitive: Primitive,
    pub needs: Vec<NeedResult>,
    pub failure: Option<String>,
}

impl PrimitiveResult {
    /// A missing required primitive blocks release; a missing alternative does not.
    pub const fn blocks(&self) -> bool {
        self.primitive.required && self.failure.is_some()
    }
}

/// One checked composition row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowResult {
    pub row: CompositionRow,
    pub primitives: Vec<PrimitiveResult>,
    pub missing_paths: Vec<&'static str>,
}

impl RowResult {
    /// Whether any required primitive failed or a path is missing.
    pub fn blocks(&self) -> bool {
        !self.missing_paths.is_empty() || self.primitives.iter().any(PrimitiveResult::blocks)
    }
}

/// A single blocking finding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Blocking {
    pub row: u8,
    pub primitive: String,
    pub dtype: Option<&'static str>,
    pub mode: Option<Mode>,
    pub reason: String,
}

/// What a primitive is checked against.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub grid: &'a Grid,
    pub facts: &'a CatalogFacts,
    pub root: &'a Path,
}

/// Checks every row against the grid, catalog facts and evidence root.
pub fn check_rows(rows: &[CompositionRow], context: Context<'_>) -> Vec<RowResult> {
    rows.iter()
        .map(|row| RowResult {
            row: *row,
            primitives: row
                .primitives
                .iter()
                .map(|primitive| check_primitive(primitive, context))
                .collect(),
            missing_paths: row
                .recipes
                .iter()
                .chain(row.tests)
                .filter(|path| !context.root.join(path).is_file())
                .copied()
                .collect(),
        })
        .collect()
}

fn check_primitive(primitive: &Primitive, context: Context<'_>) -> PrimitiveResult {
    let mut needs = Vec::new();
    let failure = match primitive.kind {
        PrimitiveKind::Api => primitive
            .evidence
            .iter()
            .find(|path| !context.root.join(path).is_file())
            .map(|path| format!("evidence file {path} does not exist")),
        PrimitiveKind::Operation | PrimitiveKind::LedgerOnly => {
            check_cells(primitive, context, &mut needs)
        }
    };

    PrimitiveResult {
        primitive: *primitive,
        needs,
        failure,
    }
}

fn check_cells(
    primitive: &Primitive,
    Context { grid, facts, .. }: Context<'_>,
    needs: &mut Vec<NeedResult>,
) -> Option<String> {
    let expected = if primitive.kind == PrimitiveKind::Operation {
        EntryKind::Operation
    } else {
        EntryKind::LedgerOnly
    };

    let registered = facts.operation(primitive.name);

    if primitive.kind == PrimitiveKind::Operation && registered.is_none() {
        return Some("not registered in Catalog::operations()".to_string());
    }

    let Some(entry) = grid
        .entries
        .get(primitive.name)
        .filter(|entry| entry.kind == expected)
    else {
        return Some("no ledger rows for this name".to_string());
    };

    let mut failures = Vec::new();
    for need in primitive.needs {
        let status = entry.cpu(need.dtype, need.mode);
        needs.push(NeedResult {
            dtype: need.dtype,
            mode: need.mode,
            status,
        });

        if status != Status::Supported {
            failures.push(format!(
                "{} {} is {}",
                need.dtype,
                need.mode.as_str(),
                status.as_str()
            ));
        } else if need.mode == Mode::Vjp && registered.is_some_and(|fact| !fact.derivative_rule) {
            failures.push(format!("{} vjp has no derivative registration", need.dtype));
        }
    }

    (!failures.is_empty()).then(|| failures.join("; "))
}

/// Blocking findings: failing cells of required primitives, or the primitive's own failure
/// (unregistered, no rows, derivative defect, missing evidence file) when no cell fails.
pub fn blocking(results: &[RowResult]) -> Vec<Blocking> {
    let mut found = Vec::new();
    for result in results {
        let row = result.row.number;

        for path in &result.missing_paths {
            found.push(Blocking {
                row,
                primitive: (*path).to_string(),
                dtype: None,
                mode: None,
                reason: "recipe or test path does not exist".to_string(),
            });
        }

        for primitive in result.primitives.iter().filter(|result| result.blocks()) {
            let failing: Vec<&NeedResult> = primitive
                .needs
                .iter()
                .filter(|need| need.status != Status::Supported)
                .collect();

            if failing.is_empty() {
                found.push(Blocking {
                    row,
                    primitive: primitive.primitive.name.to_string(),
                    dtype: None,
                    mode: None,
                    reason: primitive.failure.clone().unwrap_or_default(),
                });
            }

            for need in failing {
                found.push(Blocking {
                    row,
                    primitive: primitive.primitive.name.to_string(),
                    dtype: Some(need.dtype),
                    mode: Some(need.mode),
                    reason: format!("cell status is {}", need.status.as_str()),
                });
            }
        }
    }

    found
}
