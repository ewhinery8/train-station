//! Supported-domain rows for the cells S17.90 closes. The family name is the operation, so the
//! row attaches to that operation's grid cell.

use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};

mod edges;
mod execute;
mod fixtures;
mod scenario;
#[cfg(test)]
mod tests;

pub(in crate::correctness) use execute::{cases, execute, routes, seed_for};

const FORWARD: &[CheckKind] = &[CheckKind::ForwardStructure, CheckKind::ForwardValues];
const GRADIENT: &[CheckKind] = &[CheckKind::Vjp, CheckKind::GradientState];
const DILATION_CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::AccuracyOracle,
    CheckKind::ExpectedError,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];

pub(super) fn push(rows: &mut Vec<LedgerRow>) {
    for family in ["mean", "product", "sum_dims"] {
        cell(rows, (family, "f64"), true);
    }

    for family in [
        "logaddexp",
        "logsumexp",
        "var",
        "std",
        "norm",
        "bmm",
        "linear",
    ] {
        for dtype in ["c64", "c128"] {
            cell(rows, (family, dtype), true);
        }
    }

    for family in ["conv1d", "conv2d"] {
        for dtype in ["i8", "u8", "i16", "i32", "i64"] {
            cell(rows, (family, dtype), false);
            if dtype != "i64" {
                rows.push(dilation_row((family, dtype)));
                rows.push(LedgerRow::new_typed(
                    (
                        family,
                        0,
                        "s17_90",
                        "shape_dilation_native_unavailable",
                        dtype,
                    ),
                    ObligationKind::ReferenceGap,
                    (ReferenceNote::Unavailable, &[]),
                ));
            }
        }
    }
}

fn dilation_row((family, dtype): (&str, &'static str)) -> LedgerRow {
    LedgerRow::new_typed(
        (family, 0, "s17_90", "shape_dilation", dtype),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Unavailable, DILATION_CHECKS),
    )
}

fn cell(rows: &mut Vec<LedgerRow>, key: (&str, &'static str), gradient: bool) {
    rows.push(row(key, (0, FORWARD)));
    if gradient {
        rows.push(row(key, (1, GRADIENT)));
    }
}

fn row(key: (&str, &'static str), spec: (u32, &'static [CheckKind])) -> LedgerRow {
    let (family, dtype) = key;
    let (order, checks) = spec;
    LedgerRow::new_typed(
        (family, order, "s17_90", "answered", dtype),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    )
}
