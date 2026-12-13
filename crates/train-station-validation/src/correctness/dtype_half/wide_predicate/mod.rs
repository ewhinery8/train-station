//! Complex `eq` and `ne`, and `isnan`, `isinf` and `isfinite` on F64, F16, BF16, C64 and C128:
//! the 19 forward cells the widening tasks left without a `validate` row.
//!
//! The expectation is a component rule over the stored values and never calls the library. A
//! complex value is equal to another when both its real and its imaginary parts are equal as
//! floats (NaN is unequal to everything, signed zeros are equal), and `ne` is the disjunction of
//! the two part inequalities. A complex value is NaN or infinite when either part is, and finite
//! when both are. Every operand is first rounded to its own dtype, so a value past the F16 or
//! F32 range is judged as the infinity the dtype stores.
//! Raw half fixtures preserve NaN payloads and subnormals and use exponent/fraction expectations.

use std::sync::OnceLock;

use crate::contract::{
    EqValidation, IsFiniteValidation, IsInfValidation, IsNanValidation, NeValidation,
    ValidationOperation,
};
use crate::correctness::cases::SeedCase;
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;
use crate::{Fixture, OperationContract};

mod operand;
use operand::{Layout, Operand};

/// Scenario names start with this prefix, which routes a case to the predicate executor.
pub(in crate::correctness) const PREFIX: &str = "wide_predicate_";

const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];

/// One value of a floating or complex operand: the real part and the imaginary part.
pub(super) type Element = (f64, f64);

/// Values that separate every class a predicate reads: zeros of both signs, NaN, both infinities
/// and a value past the F16 and F32 ranges.
const SPECIAL: [f64; 8] = [
    0.0,
    -0.0,
    1.0,
    -2.5,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1e300,
];

/// Extra real values: the largest F16, one past it, and a value below the F32 subnormals.
const REAL_EXTRA: [f64; 3] = [65504.0, 70000.0, 1e-310];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Predicate {
    Eq,
    Ne,
    IsNan,
    IsInf,
    IsFinite,
}

impl Predicate {
    const ALL: [Self; 5] = [Self::Eq, Self::Ne, Self::IsNan, Self::IsInf, Self::IsFinite];

    const fn family(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::IsNan => "isnan",
            Self::IsInf => "isinf",
            Self::IsFinite => "isfinite",
        }
    }

    const fn is_binary(self) -> bool {
        matches!(self, Self::Eq | Self::Ne)
    }

    /// The dtypes this task validates: complex for the comparisons, every wide dtype for the
    /// classifications.
    const fn dtypes(self) -> &'static [&'static str] {
        if self.is_binary() {
            &["c64", "c128"]
        } else {
            &["f64", "f16", "bf16", "c64", "c128"]
        }
    }

    fn contract(self) -> OperationContract {
        match self {
            Self::Eq => EqValidation::contract(),
            Self::Ne => NeValidation::contract(),
            Self::IsNan => IsNanValidation::contract(),
            Self::IsInf => IsInfValidation::contract(),
            Self::IsFinite => IsFiniteValidation::contract(),
        }
        .dtypes(self.dtypes())
    }

    /// The component rule on two values already rounded to their dtype; unary predicates ignore
    /// `second`.
    fn holds(self, first: Element, second: Element) -> bool {
        match self {
            Self::Eq => first.0 == second.0 && first.1 == second.1,
            Self::Ne => first.0 != second.0 || first.1 != second.1,
            Self::IsNan => first.0.is_nan() || first.1.is_nan(),
            Self::IsInf => first.0.is_infinite() || first.1.is_infinite(),
            Self::IsFinite => first.0.is_finite() && first.1.is_finite(),
        }
    }
}

/// One fixture of a predicate on one dtype with its independent Bool expectation.
#[derive(Debug)]
pub(in crate::correctness) struct Row {
    predicate: Predicate,
    name: String,
    dtype: &'static str,
    fixture: Fixture,
    expected: EncodedTensor,
}

impl Row {
    fn new(predicate: Predicate, name: &str, operands: &[Operand]) -> Self {
        let dtype = operands[0].dtype;
        let (bases, tensors): (Vec<_>, Vec<_>) = operands
            .iter()
            .zip(["left", "right"])
            .map(|(operand, slot)| {
                let slot = if operands.len() == 1 { "input" } else { slot };
                operand.tensors(slot)
            })
            .unzip();

        let shapes: Vec<Vec<usize>> = operands
            .iter()
            .map(|operand| operand.shape.clone())
            .collect();

        let mut bytes = Vec::new();
        if predicate.is_binary() {
            let values: Vec<Vec<Element>> = operands.iter().map(Operand::read).collect();
            for_each_broadcast(&shapes, |_, first, second| {
                bytes.push(u8::from(
                    predicate.holds(values[0][first], values[1][second]),
                ));
            });
        } else {
            bytes = operands[0].classify(predicate);
        }

        let shape: Vec<u64> = broadcast_shape(&shapes)
            .iter()
            .map(|&axis| axis as u64)
            .collect();

        Self {
            predicate,
            name: format!("{PREFIX}{}_{dtype}_{name}", predicate.family()),
            dtype,
            fixture: Fixture::new(bases, tensors),
            expected: EncodedTensor::new(shape, bytes),
        }
    }

    pub(in crate::correctness) fn expected(&self) -> &EncodedTensor {
        &self.expected
    }

    fn ledger(&self) -> LedgerRow {
        let family = self.predicate.family();

        LedgerRow::new_typed(
            (
                family,
                0,
                &format!("{family}_cpu_scalar"),
                &self.name,
                self.dtype,
            ),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, CHECKS),
        )
    }

    fn case(&self) -> SeedCase {
        let family = self.predicate.family();

        SeedCase {
            case_id: format!("{family}-{}-0", self.name),
            family: family.to_string(),
            path: format!("{family}_cpu_scalar"),
            contract: self.predicate.contract(),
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
            checks: CHECKS.to_vec(),
            equivalence: "direct",
            gap: false,
        }
    }
}

/// `count` values taken every `step` positions from `values`, wrapping around.
fn picks(values: &[Element], count: usize, step: usize) -> Vec<Element> {
    (0..count)
        .map(|index| values[index * step % values.len()])
        .collect()
}

/// `row` repeated `rows` times: the logical values of an expanded operand.
fn repeated(row: Vec<Element>, rows: usize) -> Vec<Element> {
    (0..rows).flat_map(|_| row.clone()).collect()
}

/// Every class combination: all pairs of specials for a complex dtype, the specials and the
/// range values for a real one.
fn pool(dtype: &str) -> Vec<Element> {
    if matches!(dtype, "c64" | "c128") {
        return (0..SPECIAL.len() * SPECIAL.len())
            .map(|index| {
                (
                    SPECIAL[index / SPECIAL.len()],
                    SPECIAL[index % SPECIAL.len()],
                )
            })
            .collect();
    }

    SPECIAL
        .iter()
        .chain(&REAL_EXTRA)
        .map(|&value| (value, 0.0))
        .collect()
}

fn unary_rows(predicate: Predicate, dtype: &'static str) -> Vec<Row> {
    let pool = pool(dtype);
    let dense =
        |shape: &[usize], values: Vec<Element>| Operand::new(dtype, shape, values, Layout::Dense);
    let laid =
        |shape: &[usize], layout, count| Operand::new(dtype, shape, picks(&pool, count, 5), layout);
    let row = |name: &str, operand: Operand| Row::new(predicate, name, &[operand]);
    let expanded = Operand::new(
        dtype,
        &[4, 5],
        repeated(picks(&pool, 5, 5), 4),
        Layout::Expanded,
    );

    let mut rows = vec![
        row("special", dense(&[pool.len()], pool.clone())),
        row("tail_33", dense(&[33], picks(&pool, 33, 5))),
        row("empty", dense(&[0, 3], Vec::new())),
        row("transposed", laid(&[4, 3], Layout::Transposed, 12)),
        row("offset", laid(&[9], Layout::Offset, 9)),
        row("expanded", expanded),
    ];

    if matches!(dtype, "f16" | "bf16") {
        rows.extend(raw_half_rows(predicate, dtype));
    }

    rows
}

fn raw_half_rows(predicate: Predicate, dtype: &'static str) -> Vec<Row> {
    let (exponent, fraction, quiet, normal) = if dtype == "f16" {
        (0x7c00, 0x03ff, 0x0200, 0x0400)
    } else {
        (0x7f80, 0x007f, 0x0040, 0x0080)
    };

    // Both signs of zeros, minimum/maximum subnormals, minimum normals, infinities,
    // signaling NaNs and quiet NaNs with distinct nonzero payloads.
    let pool = [
        0,
        0x8000,
        1,
        0x8001,
        fraction,
        0x8000 | fraction,
        normal,
        0x8000 | normal,
        exponent,
        0x8000 | exponent,
        exponent | 1,
        0x8000 | exponent | 1,
        exponent | quiet | 0x15,
        0x8000 | exponent | quiet | 0x2a,
        exponent | fraction,
        0x8000 | exponent | fraction,
    ];
    let tail: Vec<u16> = (0..33)
        .map(|index| pool[(index + 10) % pool.len()])
        .collect();
    let row = |name, shape: &[usize], bits, layout| {
        Row::new(
            predicate,
            name,
            &[Operand::half_bits(dtype, shape, bits, layout)],
        )
    };

    vec![
        row("raw_half_tail_33", &[33], tail.clone(), Layout::Dense),
        row("raw_half_offset", &[33], tail.clone(), Layout::Offset),
        row("raw_half_transposed", &[3, 11], tail, Layout::Transposed),
        row(
            "raw_half_expanded",
            &[3, 16],
            pool.repeat(3),
            Layout::Expanded,
        ),
    ]
}

fn binary_rows(predicate: Predicate, dtype: &'static str) -> Vec<Row> {
    let pool = pool(dtype);
    let dense =
        |shape: &[usize], values: Vec<Element>| Operand::new(dtype, shape, values, Layout::Dense);
    let laid =
        |shape: &[usize], layout, count| Operand::new(dtype, shape, picks(&pool, count, 5), layout);
    let row = |name: &str, left: Operand, right: Operand| Row::new(predicate, name, &[left, right]);
    let expanded = Operand::new(
        dtype,
        &[4, 5],
        repeated(picks(&pool, 5, 3), 4),
        Layout::Expanded,
    );
    let reversed = |count: usize| -> Vec<Element> {
        let mut values = picks(&pool, count, 5);
        values.reverse();
        values
    };

    vec![
        // The same values on both sides: equal except where a part is NaN.
        row(
            "same",
            dense(&[pool.len()], pool.clone()),
            dense(&[pool.len()], pool.clone()),
        ),
        // A rotation of the pool pairs every class with every other.
        row(
            "cross",
            dense(&[pool.len()], pool.clone()),
            dense(&[pool.len()], picks(&pool, pool.len(), 7)),
        ),
        row(
            "tail_33",
            dense(&[33], picks(&pool, 33, 5)),
            dense(&[33], reversed(33)),
        ),
        row(
            "empty",
            dense(&[0, 3], Vec::new()),
            dense(&[3], picks(&pool, 3, 5)),
        ),
        // The right row repeats the first row of the left operand, so one row is equal.
        row(
            "broadcast",
            laid(&[4, 3], Layout::Dense, 12),
            dense(&[3], picks(&pool, 3, 5)),
        ),
        row(
            "transposed",
            laid(&[4, 3], Layout::Transposed, 12),
            dense(&[3], picks(&pool, 3, 5)),
        ),
        row(
            "offset",
            laid(&[9], Layout::Offset, 9),
            dense(&[9], reversed(9)),
        ),
        row("expanded", expanded, dense(&[5], picks(&pool, 5, 5))),
    ]
}

/// Every row, built once.
fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        Predicate::ALL
            .into_iter()
            .flat_map(|predicate| {
                predicate.dtypes().iter().flat_map(move |&dtype| {
                    if predicate.is_binary() {
                        binary_rows(predicate, dtype)
                    } else {
                        unary_rows(predicate, dtype)
                    }
                })
            })
            .collect()
    })
}

/// The row a seed case names by its scenario.
pub(in crate::correctness) fn named(scenario: &str) -> Option<&'static Row> {
    rows().iter().find(|row| row.name == scenario)
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    rows().iter().map(Row::ledger).collect()
}

/// The cases of one operation family; none for a family this module does not own.
pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    rows()
        .iter()
        .filter(|row| row.predicate.family() == family)
        .map(Row::case)
        .collect()
}

#[cfg(test)]
mod tests;
