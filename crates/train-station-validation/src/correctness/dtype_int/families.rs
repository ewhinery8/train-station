//! The scenario table of the integer matrix: the families in ledger order, each family's
//! contract, catalog operation, ledger path and scenario builder (`table.rs`), and the ledger rows
//! and expectations derived from the scenarios.

mod table;

use crate::OperationContract;
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_int::{
    Expect, Floats, Scenario, binary, cast, classify, extrema, floor_division, gaps, reduce,
    structural, structural_write, unary,
};
use crate::correctness::{LedgerRow, ReferenceNote};
use table::TABLE;

/// How a family's scenarios are built.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Builder {
    FloorDivision,
    Reduce,
    LogSumExp,
    Scan,
    Contraction,
    Extrema,
    Cast,
    Promote,
    CausalMask,
    Unary,
    PromotedUnary,
    PromotedPair,
    Classify,
    Arithmetic,
    Power,
    StructuralWrite,
    Structural,
}

impl Builder {
    fn build(self, family: &str) -> Vec<Scenario> {
        match self {
            Self::FloorDivision => floor_division::scenarios(),
            Self::Reduce => reduce::family(family),
            Self::LogSumExp => super::logsumexp::scenarios(),
            Self::Scan => super::scan::family(family),
            Self::Contraction => super::contraction::family(family),
            Self::Extrema => extrema::family(family),
            Self::Cast => cast::cast(),
            Self::Promote => cast::promote(),
            Self::CausalMask => classify::causal_masks(),
            Self::Unary => unary::family(family),
            Self::PromotedUnary => super::promoted::family(family),
            Self::PromotedPair => super::promoted_pair::family(family),
            Self::Classify => classify::family(family),
            Self::Arithmetic => {
                binary::family(binary::Op::of_family(family).expect("an arithmetic family"))
            }
            Self::Power => super::power::scenarios(family),
            Self::StructuralWrite => structural_write::family(family),
            Self::Structural => structural::family(family),
        }
    }
}

/// One family of the integer matrix.
#[derive(Clone, Copy, Debug)]
struct Family {
    name: &'static str,
    contract: fn() -> OperationContract,
    /// The catalog operation whose kernels the family exercises (for forced dispatch paths).
    operation: &'static str,
    /// The kernel path name the family's ledger rows are filed under.
    ledger_path: &'static str,
    builder: Builder,
}

/// The names of the table's families, in ledger order.
#[cfg(test)]
const fn names<const COUNT: usize>(table: &[Family; COUNT]) -> [&'static str; COUNT] {
    let mut names = [""; COUNT];
    let mut index = 0;
    while index < COUNT {
        names[index] = table[index].name;
        index += 1;
    }
    names
}

/// Families of the integer matrix, in ledger order.
#[cfg(test)]
pub(super) const FAMILIES: &[&str] = &names(&TABLE);

fn family_row(family: &str) -> Option<&'static Family> {
    TABLE.iter().find(|row| row.name == family)
}

/// Whether `family` belongs to the integer matrix.
pub(in crate::correctness) fn is_int_family(family: &str) -> bool {
    family_row(family).is_some()
}

/// Contract of an integer family.
pub(in crate::correctness) fn contract_of(family: &str) -> Option<OperationContract> {
    family_row(family).map(|row| (row.contract)())
}

/// The catalog operation whose kernels a family exercises (for forced dispatch paths).
pub(in crate::correctness) fn catalog_operation(family: &str) -> &'static str {
    family_row(family)
        .expect("a family of the integer matrix")
        .operation
}

/// Ledger path of a family: the kernel path name the rows are filed under.
pub(super) fn ledger_path(family: &str) -> String {
    family_row(family)
        .expect("a family of the integer matrix")
        .ledger_path
        .to_string()
}

/// The shared scenario table, generated once per process.
pub(in crate::correctness) fn scenarios(family: &str) -> Vec<Scenario> {
    type Tables = std::collections::HashMap<&'static str, std::sync::OnceLock<Vec<Scenario>>>;
    static TABLES: std::sync::OnceLock<Tables> = std::sync::OnceLock::new();

    let tables = TABLES.get_or_init(|| {
        TABLE
            .iter()
            .map(|row| (row.name, std::sync::OnceLock::new()))
            .collect()
    });

    tables
        .get(family)
        .expect("a family of the integer matrix")
        .get_or_init(|| build_scenarios(family))
        .clone()
}

fn build_scenarios(family: &str) -> Vec<Scenario> {
    let row = family_row(family).expect("a family of the integer matrix");
    let mut out = row.builder.build(family);

    if family.ends_with("_host")
        || (family.ends_with("_int") && family != "cast_int" && family != "promote_int")
    {
        // One observed default dispatch per family, on the dtype every ISA width covers.
        if let Some(plain) = out.iter().find(|row| row.dtype == "i32").cloned() {
            out.push(
                Scenario {
                    name: "automatic".to_string(),
                    ..plain
                }
                .dispatch(),
            );
        }
    }

    out
}

pub(super) fn ledger_row(family: &str, scenario: &Scenario) -> LedgerRow {
    LedgerRow::new_typed(
        (
            family,
            0,
            &ledger_path(family),
            &scenario.name,
            scenario.dtype,
        ),
        scenario.kind,
        (
            if scenario.reference {
                ReferenceNote::Available
            } else {
                ReferenceNote::Unavailable
            },
            scenario.checks(),
        ),
    )
}

/// The expectation of a seed case, from the scenario table (built once, keyed by ledger row).
pub(in crate::correctness) fn expected(case: &SeedCase) -> Option<Expect> {
    expectation(case).map(|(expect, _, _)| expect)
}

/// The exact bytes of the second output of a paired call (`None` for a single output).
pub(in crate::correctness) fn companion(case: &SeedCase) -> Option<Vec<u8>> {
    expectation(case).and_then(|(_, _, indices)| indices)
}

/// How the float elements of the case's result compare (`None` for an integer or Bool result:
/// the bytes are exact).
pub(in crate::correctness) fn nan_rule(case: &SeedCase) -> Option<Floats> {
    expectation(case).and_then(|(_, rule, _)| rule)
}

/// A scenario's expectation, float rule and the bytes of its optional second output.
type Expectation = (Expect, Option<Floats>, Option<Vec<u8>>);

fn expectation(case: &SeedCase) -> Option<Expectation> {
    static EXPECTATIONS: std::sync::OnceLock<std::collections::HashMap<String, Expectation>> =
        std::sync::OnceLock::new();

    let table = EXPECTATIONS.get_or_init(|| {
        TABLE
            .iter()
            .flat_map(|row| {
                scenarios(row.name).into_iter().map(|scenario| {
                    (
                        ledger_row(row.name, &scenario).id().to_string(),
                        (
                            scenario.expect,
                            scenario
                                .floats
                                .or_else(|| Floats::real_of_width(scenario.float_width)),
                            scenario.indices,
                        ),
                    )
                })
            })
            .collect()
    });

    let id = case.obligation_ids.first()?;
    table.get(id.split("/force/").next().unwrap_or(id)).cloned()
}

/// Ledger rows of the integer matrix.
pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows: Vec<LedgerRow> = TABLE
        .iter()
        .flat_map(|row| {
            scenarios(row.name)
                .into_iter()
                .map(|scenario| ledger_row(row.name, &scenario))
        })
        .collect();
    rows.extend(gaps::rows());
    rows
}
