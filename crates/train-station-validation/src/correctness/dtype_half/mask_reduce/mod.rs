//! Exact all/any expectations from fixture truth flags, without numeric narrowing.

use std::sync::OnceLock;

use train_station::ReduceOptions;

use crate::contract::{AllValidation, AnyValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::operand_view::Read;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;
use crate::{Fixture, OperationContract, ValidationOperation};

mod operand;
use operand::Operand;

pub(in crate::correctness) const PREFIX: &str = "mask_truth_";
const FAMILIES: &[&str] = &["all", "any"];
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
    options: ReduceOptions,
    expected: EncodedTensor,
    native: bool,
}

impl Row {
    fn new(identity: (&'static str, &str), operand: Operand, options: ReduceOptions) -> Self {
        let (family, label) = identity;
        let expected = reduce(
            &operand.shape(),
            &operand.truth(),
            (&options, family == "all"),
        );
        let (base, tensor) = operand.tensors("input");

        Self {
            family,
            dtype: operand.dtype,
            name: format!("{PREFIX}{family}_{}_{label}", operand.dtype),
            fixture: Fixture::new(vec![base], vec![tensor]),
            options,
            expected,
            native: !matches!(operand.dtype, "i128" | "u128"),
        }
    }

    #[inline]
    pub(in crate::correctness) const fn expected(&self) -> &EncodedTensor {
        &self.expected
    }

    const fn checks(&self) -> &'static [CheckKind] {
        if self.native { PARITY } else { INDEPENDENT }
    }

    fn ledger(&self) -> LedgerRow {
        LedgerRow::new_typed(
            (
                self.family,
                0,
                &format!("{}_cpu_scalar", self.family),
                &self.name,
                self.dtype,
            ),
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
            path: format!("{}_cpu_scalar", self.family),
            contract: contract(self.family),
            fixture: self.fixture.clone(),
            attributes: self.options.encode(),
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

/// Fold independently supplied truth flags by logical coordinates, rather than storage masks.
fn reduce(
    shape: &[usize],
    truth: &[bool],
    (options, all): (&ReduceOptions, bool),
) -> EncodedTensor {
    let axes: Vec<_> = if options.dims().is_empty() {
        (0..shape.len()).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|&axis| {
                if axis < 0 {
                    (shape.len() as isize + axis) as usize
                } else {
                    axis as usize
                }
            })
            .collect()
    };
    let output_shape: Vec<_> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| {
            if !axes.contains(&axis) {
                Some(extent)
            } else if options.keepdim() {
                Some(1)
            } else {
                None
            }
        })
        .collect();

    let mut output = vec![u8::from(all); output_shape.iter().product()];
    // Locate the element's logical coordinates, then fold it into the cell of the kept axes.
    for (index, &flag) in truth.iter().enumerate() {
        let mut remainder = index;
        let mut coordinate = vec![0; shape.len()];

        for axis in (0..shape.len()).rev() {
            coordinate[axis] = remainder % shape[axis];
            remainder /= shape[axis];
        }

        let mut destination = 0;
        for (axis, &extent) in shape.iter().enumerate() {
            if !axes.contains(&axis) {
                destination = destination * extent + coordinate[axis];
            }
        }

        if all {
            output[destination] &= u8::from(flag);
        } else {
            output[destination] |= u8::from(flag);
        }
    }

    EncodedTensor::new(
        output_shape
            .into_iter()
            .map(|extent| extent as u64)
            .collect(),
        output,
    )
}

fn contract(family: &str) -> OperationContract {
    match family {
        "all" => AllValidation::contract(),
        "any" => AnyValidation::contract(),
        _ => unreachable!("truth-reduction family"),
    }
}

fn dtype_rows(family: &'static str, dtype: &'static str) -> Vec<Row> {
    let row = |label: &str, operand, options| Row::new((family, label), operand, options);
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
            ReduceOptions::all(),
        ),
        row(
            "element_truth",
            Operand::new(dtype, &[operand::pool(dtype).len(), 1], 0),
            ReduceOptions::new([1], false),
        ),
        row(
            "empty",
            Operand::new(dtype, &[0, 3], 0),
            ReduceOptions::new([0], false),
        ),
        row(
            "zero_output",
            Operand::new(dtype, &[0, 3], 0),
            ReduceOptions::new([1], false),
        ),
        row("scalar", Operand::new(dtype, &[], 1), ReduceOptions::all()),
        row(
            "n10_heap_rank",
            Operand::new(dtype, &[2, 1, 1, 1, 1, 1, 1, 1, 2], 1),
            ReduceOptions::new([-1], true),
        ),
        row(
            "n10_large_empty_whole",
            Operand::new(dtype, &[1 << 30, 1 << 30, 0], 0),
            ReduceOptions::all(),
        ),
        row(
            "n10_large_empty_axis",
            Operand::new(dtype, &[1 << 30, 1 << 30, 0], 0),
            ReduceOptions::new([0], false),
        ),
        row(
            "tail_33",
            Operand::new(dtype, &[33], 0),
            ReduceOptions::all(),
        ),
        row("offset", offset, ReduceOptions::all()),
        row("transposed", transposed, ReduceOptions::new([0], false)),
        row("expanded", expanded, ReduceOptions::new([1], true)),
        row(
            "multi_axis",
            Operand::new(dtype, &[2, 3, 5], 1),
            ReduceOptions::new([0, -1], false),
        ),
        row(
            "multi_axis_keepdim",
            Operand::new(dtype, &[2, 3, 5], 2),
            ReduceOptions::new([-1, 0], true),
        ),
        row(
            "all_axes_keepdim",
            Operand::new(dtype, &[2, 3], 0),
            ReduceOptions::new([], true),
        ),
        row(
            "first_decisive",
            Operand::decisive(dtype, family == "all", Some(0)),
            ReduceOptions::all(),
        ),
        row(
            "last_decisive",
            Operand::decisive(dtype, family == "all", Some(32)),
            ReduceOptions::all(),
        ),
        row(
            "no_decisive",
            Operand::decisive(dtype, family == "all", None),
            ReduceOptions::all(),
        ),
    ]
}

fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        FAMILIES
            .iter()
            .flat_map(|&family| {
                DTYPES
                    .iter()
                    .flat_map(move |&dtype| dtype_rows(family, dtype))
            })
            .collect()
    })
}

pub(in crate::correctness) fn named(name: &str) -> Option<&'static Row> {
    rows().iter().find(|row| row.name == name)
}

pub(in crate::correctness) fn dtype(case: &SeedCase) -> Option<&'static str> {
    named(&case.scenario).map(|row| row.dtype)
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    rows()
        .iter()
        .filter(|row| row.family == family)
        .map(Row::case)
        .collect()
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut ledger: Vec<_> = rows().iter().map(Row::ledger).collect();
    for family in FAMILIES {
        for dtype in ["i128", "u128"] {
            ledger.push(LedgerRow::new_typed(
                (
                    family,
                    0,
                    &format!("{family}_cpu_scalar"),
                    "native_unavailable",
                    dtype,
                ),
                ObligationKind::ReferenceGap,
                (ReferenceNote::Unavailable, &[]),
            ));
        }
    }

    ledger
}

#[cfg(test)]
mod tests;
