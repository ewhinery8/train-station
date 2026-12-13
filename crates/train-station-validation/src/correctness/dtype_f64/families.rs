//! The scenario table of the F64 matrix: the families in ledger order, each family's contract,
//! ledger path and scenario builder (`table.rs`), and the ledger rows and seed cases derived from
//! them.

mod table;

use train_station::F64_DTYPE;

use crate::OperationContract;
use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_f64::{
    Expect, NARROWED_SCENARIO, Scenario, attr, binary, cast, fixture, pointwise, pow, projection,
    reduce, unary,
};
use crate::correctness::shipping::FORWARD_CHECKS;
use crate::correctness::{LedgerRow, ObligationKind, ReferenceNote};
use crate::support_ledger::spec::{INTERNAL_OPERATIONS, NO_ATEN_COUNTERPART, OUTPUT_DOMAINS};
use table::TABLE;

/// How a family's scenarios are built.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Builder {
    Binary,
    Pow,
    Pointwise,
    Square,
    Sign,
    Exp,
    Log,
    RootTrig,
    InverseHyper,
    Activation,
    Attribute,
    Sum,
    Moment,
    Norm,
    Normalization,
    Attention,
    CrossEntropy,
    LogSumExp,
    Softmax,
    Matmul,
    Projection,
    Copy,
    Cast,
}

impl Builder {
    fn build(self, family: &str) -> Vec<Scenario> {
        match self {
            Self::Binary => binary::binary(family),
            Self::Pow => pow::scenarios(family),
            Self::Pointwise => pointwise::scenarios(family),
            Self::Square => binary::square(),
            Self::Sign => unary::sign_family(family),
            Self::Exp => unary::exp_family(family),
            Self::Log => unary::log_family(family),
            Self::RootTrig => unary::root_trig_family(family),
            Self::InverseHyper => unary::inverse_hyper_family(family),
            Self::Activation => unary::activation_family(family),
            Self::Attribute => attr::attribute_family(family),
            Self::Sum => reduce::sum(),
            Self::Moment => super::moment::scenarios(family),
            Self::Norm => super::norm::scenarios(family),
            Self::Normalization => super::normalization::scenarios(family),
            Self::Attention => super::attention::scenarios(),
            Self::CrossEntropy => super::cross_entropy::scenarios(),
            Self::LogSumExp => super::logsumexp::scenarios(family),
            Self::Softmax => super::softmax::scenarios(family),
            Self::Matmul => reduce::matmul(),
            Self::Projection => projection::scenarios(family),
            Self::Copy => cast::copy(),
            Self::Cast => cast::cast(family),
        }
    }
}

/// One family of the F64 matrix.
#[derive(Clone, Copy, Debug)]
struct Family {
    name: &'static str,
    contract: fn() -> OperationContract,
    /// The scalar kernel the family's ledger rows are filed under.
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

/// Families of the F64 matrix, in ledger order.
#[cfg(test)]
pub(super) const FAMILIES: &[&str] = &names(&TABLE);

fn family_row(family: &str) -> Option<&'static Family> {
    TABLE.iter().find(|row| row.name == family)
}

/// Whether `family` belongs to the F64 matrix (judged by the F64 engine).
pub(in crate::correctness) fn is_f64_family(family: &str) -> bool {
    family_row(family).is_some()
}

/// Contract of an F64 family.
pub(super) fn contract_of(family: &str) -> Option<OperationContract> {
    family_row(family).map(|row| (row.contract)())
}

/// Ledger path of a family (its scalar kernel, as the F32 rows use `<op>_cpu_scalar`).
pub(super) fn ledger_path(family: &str) -> &'static str {
    family_row(family)
        .expect("a family of the F64 matrix")
        .ledger_path
}

/// Whether a scenario is re-run once per registered kernel path under `--all-dispatch-paths`
/// (the large ones are covered by the invariance sweep, which forces every schedule).
pub(in crate::correctness) fn forces_each_path(family: &str, scenario: &str) -> bool {
    // The F32 kernels serve this call; the invariance sweep forces them (`force_configs`).
    if scenario == NARROWED_SCENARIO {
        return false;
    }
    // `contiguous()` of a packed source is the source itself: no copy kernel runs to force.
    if family == "copy_f64" && !matches!(scenario, "view" | "expanded") {
        return false;
    }

    let heavy_prefix = scenario.starts_with("large_") || scenario.starts_with("team4");
    let heavy_name = matches!(
        scenario,
        "accumulation"
            | "strided_blocks"
            | "blocked_160"
            | "square_70"
            | "tall_k"
            | "automatic"
            | "tile_1023"
            | "tile_1025"
            | "width_2047"
            | "width_2048"
            | "width_2049"
    );

    !(heavy_prefix || heavy_name)
}

/// The scenario table of a family.
pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    family_row(family).map_or_else(Vec::new, |row| row.builder.build(family))
}

/// Seed cases of an F64 family (forced-path copies are added by `seed_cases_for`).
pub(in crate::correctness) fn family_cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let contract =
        contract_of(family).ok_or_else(|| ValidationError::setup("not an F64 family"))?;
    let path = ledger_path(family);
    let mut cases = Vec::new();
    for scenario in scenarios(family) {
        let fixture = fixture(&scenario.operands)?;

        let error_kind = match scenario.expect {
            Expect::Error(kind) => Some(kind),
            Expect::Value => None,
        };

        cases.push(SeedCase {
            case_id: format!("{family}-{}-{}", scenario.name, scenario.order),
            family: family.to_string(),
            path: path.to_string(),
            contract,
            fixture,
            attributes: scenario.attributes.clone(),
            scenario: scenario.name.clone(),
            obligation_ids: vec![ledger_row(family, &scenario).id().to_string()],
            derivative_order: scenario.order,
            expected_error: error_kind.is_some(),
            expected_error_kind: error_kind,
            seed: None,
            seed_wide: scenario.seed.clone(),
            force_path: None,
            checks: scenario.checks.to_vec(),
            equivalence: scenario.equivalence.as_str(),
            gap: false,
        });
    }

    Ok(cases)
}

/// The dtype of a family's ledger rows: the operand (source) dtype the registry declares, as for
/// every `cast` row. `cast_f32_to_f64` reads F32 and returns F64, so it is an F32 row; the other
/// families, including `cast_f64_to_f32`, read F64.
pub(in crate::correctness) fn row_dtype(family: &str) -> &'static str {
    if family == "cast_f32_to_f64" {
        "f32"
    } else {
        "f64"
    }
}

fn ledger_row(family: &str, scenario: &Scenario) -> LedgerRow {
    LedgerRow::new_typed(
        (
            family,
            scenario.order,
            ledger_path(family),
            &scenario.name,
            row_dtype(family),
        ),
        scenario.kind,
        (ReferenceNote::Available, scenario.checks),
    )
}

/// Ledger rows of the F64 matrix plus one recorded gap per registered operation that still
/// refuses F64 with a checked `ErrorKind::Dtype` error.
pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows = Vec::new();
    for row in &TABLE {
        for scenario in scenarios(row.name) {
            rows.push(ledger_row(row.name, &scenario));
        }
    }

    // One recorded gap per operation that still refuses F64, under its own pseudo-family so it
    // never mixes with the operation's F32 rows.
    for operation in unsupported_operations() {
        rows.push(LedgerRow::new_typed(
            (GAP_FAMILY, 0, &operation, "dtype_error", "f64"),
            ObligationKind::FutureGap,
            (ReferenceNote::Available, FORWARD_CHECKS),
        ));
    }

    rows
}

/// Pseudo-family of the recorded gaps: the ledger path names the operation that refuses F64.
pub(super) const GAP_FAMILY: &str = "dtype_f64_gap";

/// Integer-only operations and the representation-specific `copy_host` route: the public
/// copy families cover F64 through its own copy kernel, so these carry no F64 gap row.
const NOT_FLOAT_OPERATIONS: &[&str] = &[
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "copy_host",
    "shift_left",
    "shift_right",
];

/// Public operations whose catalog domain omits F64, excluding named internal owners and
/// composed public routes that already declare an F64 output.
pub(super) fn unsupported_operations() -> Vec<String> {
    let runtime = train_station::default_runtime().expect("built-in runtime");
    let mut names: Vec<_> = runtime
        .catalog()
        .operations()
        .iter()
        .filter(|operation| {
            let name = operation.identity().name;
            !operation.domain().dtypes.permits(F64_DTYPE.identity())
                && !NOT_FLOAT_OPERATIONS.contains(&name)
                && !NO_ATEN_COUNTERPART.contains(&name)
                && !INTERNAL_OPERATIONS
                    .iter()
                    .any(|(internal, _)| *internal == name)
                && !OUTPUT_DOMAINS
                    .iter()
                    .any(|(operation, dtypes)| *operation == name && dtypes.contains(&"f64"))
        })
        .map(|operation| operation.identity().name.to_string())
        .collect();
    names.sort_unstable();
    names
}
