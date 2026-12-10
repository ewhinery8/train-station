//! All-dtype logical fixtures with exact, independently specified truth expectations.

use std::sync::OnceLock;

use crate::contract::{LogicalAndValidation, LogicalNotValidation, LogicalOrValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::operand_view::Read;
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;
use crate::{Fixture, OperationContract, ValidationOperation};

mod operand;
use operand::Operand;

pub(in crate::correctness) const PREFIX: &str = "logical_truth_";
pub(in crate::correctness) const FAMILIES: &[&str] = &["logical_and", "logical_or", "logical_not"];
const DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];
const PARITY: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];

#[derive(Debug)]
pub(in crate::correctness) struct Row {
    family: &'static str,
    dtype: &'static str,
    name: String,
    fixture: Fixture,
    expected: EncodedTensor,
    native: bool,
}

impl Row {
    fn new(family: &'static str, label: &str, operands: &[Operand]) -> Self {
        let shapes: Vec<_> = operands.iter().map(Operand::shape).collect();
        let flags: Vec<_> = operands.iter().map(Operand::truth).collect();

        let mut bytes = Vec::new();
        if family == "logical_not" {
            bytes.extend(flags[0].iter().map(|flag| u8::from(!flag)));
        } else {
            for_each_broadcast(&shapes, |_, left, right| {
                bytes.push(u8::from(if family == "logical_and" {
                    flags[0][left] && flags[1][right]
                } else {
                    flags[0][left] || flags[1][right]
                }));
            });
        }

        let (bases, tensors) = operands
            .iter()
            .zip(["left", "right"])
            .map(|(operand, name)| operand.tensors(name))
            .unzip();
        let native = operands
            .iter()
            .all(|operand| !matches!(operand.dtype, "u16" | "u32" | "u64" | "i128" | "u128"));
        let dtype = operands[0].dtype;

        Self {
            family,
            dtype,
            name: format!("{PREFIX}{family}_{dtype}_{label}"),
            fixture: Fixture::new(bases, tensors),
            expected: EncodedTensor::new(
                broadcast_shape(&shapes)
                    .iter()
                    .map(|&axis| axis as u64)
                    .collect(),
                bytes,
            ),
            native,
        }
    }

    #[inline]
    pub(in crate::correctness) const fn expected(&self) -> &EncodedTensor {
        &self.expected
    }

    fn path(&self) -> String {
        if self
            .fixture
            .bases()
            .iter()
            .all(|base| base.dtype() == "bool")
        {
            format!("{}_cpu_scalar", self.family)
        } else {
            format!("{}_truth_cpu", self.family)
        }
    }

    const fn checks(&self) -> &'static [CheckKind] {
        if self.native { PARITY } else { INDEPENDENT }
    }

    fn ledger(&self) -> LedgerRow {
        LedgerRow::new_typed(
            (self.family, 0, &self.path(), &self.name, self.dtype),
            ObligationKind::SupportedDomain,
            (
                if self.native {
                    ReferenceNote::Available
                } else {
                    ReferenceNote::Unavailable
                },
                self.checks(),
            ),
        )
    }

    fn case(&self) -> SeedCase {
        SeedCase {
            case_id: format!("{}-{}-0", self.family, self.name),
            family: self.family.to_string(),
            path: self.path(),
            contract: contract(self.family),
            fixture: self.fixture.clone(),
            attributes: Vec::new(),
            scenario: self.name.clone(),
            obligation_ids: vec![self.ledger().id().to_string()],
            derivative_order: 0,
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: self.checks().to_vec(),
            equivalence: "direct",
            gap: false,
        }
    }
}

fn contract(family: &str) -> OperationContract {
    match family {
        "logical_and" => LogicalAndValidation::contract(),
        "logical_or" => LogicalOrValidation::contract(),
        "logical_not" => LogicalNotValidation::contract(),
        _ => unreachable!("logical family"),
    }
}

fn dtype_rows(family: &'static str, dtype: &'static str) -> Vec<Row> {
    let row = |name: &str, left: Operand| {
        if family == "logical_not" {
            Row::new(family, name, &[left])
        } else {
            let shape = left.shape();
            let right = Operand::new(dtype, &shape, 3);
            Row::new(family, name, &[left, right])
        }
    };
    let mut offset = Operand::new(dtype, &[33], 0);
    offset.read = Read::Offset(1);
    let mut transposed = Operand::new(dtype, &[3, 11], 1);
    transposed.read = Read::Transposed;
    let mut expanded = Operand::new(dtype, &[1, 11], 2);
    expanded.read = Read::Expanded(vec![3, 11]);

    vec![
        row(
            "special",
            Operand::new(dtype, &[operand::pool(dtype).len()], 0),
        ),
        row("empty", Operand::new(dtype, &[0, 3], 0)),
        row("scalar", Operand::new(dtype, &[], 1)),
        row("tail_33", Operand::new(dtype, &[33], 0)),
        row("offset", offset),
        row("transposed", transposed),
        row("expanded", expanded),
    ]
}

fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let mut rows = Vec::new();
        for &family in FAMILIES {
            for &dtype in DTYPES {
                rows.extend(dtype_rows(family, dtype));
                if family == "logical_not" {
                    continue;
                }
                for &right in DTYPES {
                    if right == dtype {
                        continue;
                    }
                    // Right-aligned row broadcasting and unequal native storage widths.
                    rows.push(Row::new(
                        family,
                        &format!("mixed_{right}"),
                        &[
                            Operand::new(dtype, &[3, 11], 0),
                            Operand::new(right, &[11], 2),
                        ],
                    ));
                }
            }
        }
        rows
    })
}

pub(in crate::correctness) fn named(name: &str) -> Option<&'static Row> {
    rows().iter().find(|row| row.name == name)
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    rows()
        .iter()
        .filter(|row| row.family == family)
        .map(Row::case)
        .collect()
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows: Vec<_> = rows().iter().map(Row::ledger).collect();

    // Preserve the native refusal/no-scalar-type distinction beside independent candidate rows.
    for &family in FAMILIES {
        for dtype in ["u16", "u32", "u64", "i128", "u128"] {
            rows.push(LedgerRow::new_typed(
                (
                    family,
                    0,
                    &format!("{family}_truth_cpu"),
                    "native_unavailable",
                    dtype,
                ),
                ObligationKind::ReferenceGap,
                (ReferenceNote::Unavailable, &[]),
            ));
        }
    }

    rows
}

#[cfg(test)]
mod tests;
