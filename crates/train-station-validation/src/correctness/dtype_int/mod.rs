//! The integer matrix: casts and promotion, and the structural operations on Bool and the ten
//! integer dtypes (`*_host`). Judged by the exact-integer oracle, and by LibTorch wherever it
//! has the dtype and the operation.
//!
//! The scenario table owns each exact expectation, ledger row and seed case.

mod bf16_float;
mod bf16_source;
mod binary;
mod c128_source;
mod c64_float;
mod c64_source;
mod cast;
mod clamp;
mod classify;
mod contraction;
mod edges;
mod extrema;
mod fallible;
mod families;
mod float_compare;
mod float_extents;
mod float_quotient;
pub(crate) mod floor_division;
mod force;
mod force_probes;
mod gaps;
mod grid;
mod half_float;
mod half_source;
pub(in crate::correctness) mod logsumexp;
mod mixed;
mod nan_compare;
mod op;
mod operand;
mod power;
pub(in crate::correctness) mod promoted;
mod promoted_pair;
mod reduce;
mod scan;
mod seed;
mod structural;
mod structural_write;
#[cfg(test)]
pub(crate) mod tests;
mod unary;
mod values;

use super::{CheckKind, ObligationKind};
use crate::correctness::cases::SeedCase;
use crate::correctness::shipping::{DISPATCH_CHECKS, ERROR_CHECKS};
#[cfg(test)]
use families::FAMILIES;
pub(super) use families::{
    catalog_operation, companion, contract_of, expected, is_int_family, ledger_rows, nan_rule,
    scenarios,
};
use families::{ledger_path, ledger_row};
pub(super) use force::{
    cast_configs, classification_configs, force_configs, paths_for_case, result_dtype, serves,
};
pub(super) use gaps::{complex_rows as complex_gap_rows, half_rows as half_gap_rows};
pub(super) use nan_compare::Floats;
pub(super) use operand::Operand;
pub(super) use seed::family_cases;
use train_station::ErrorKind;

#[cfg(test)]
use seed::seed_case;

const VALUE_REFERENCE: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const VALUE_REFERENCE_INVARIANT: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
const ERROR_INVARIANT: &[CheckKind] = &[CheckKind::ExpectedError, CheckKind::CanonicalInvariance];
const VALUE_ORACLE: &[CheckKind] = &[CheckKind::AccuracyOracle];
const VALUE_ORACLE_INVARIANT: &[CheckKind] =
    &[CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance];

/// What a scenario expects of the call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Expect {
    /// The output's shape and exact bytes.
    Value { shape: Vec<usize>, bytes: Vec<u8> },
    /// An operation error of this kind; for a failing conversion, at this logical index.
    Error {
        kind: ErrorKind,
        index: Option<usize>,
    },
}

/// One case of the matrix.
#[derive(Clone, Debug)]
pub(super) struct Scenario {
    pub name: String,
    /// Ledger dtype column: the element or source dtype.
    pub dtype: &'static str,
    pub operands: Vec<Operand>,
    pub attributes: Vec<u8>,
    pub expect: Expect,
    pub kind: ObligationKind,
    /// LibTorch runs the same fixture and its bytes are compared.
    pub reference: bool,
    /// The output is re-run under forced worker counts and must match bit for bit.
    pub invariance: bool,
    /// Only the default dispatch is observed.
    pub dispatch_only: bool,
    /// Byte width of the float elements of the result, or 0 when the result is not a float: the
    /// payload and sign of a NaN are no part of the operation's contract, so LibTorch's bytes
    /// agree with ours when both elements are NaN.
    pub float_width: usize,
    /// The result holds floats or complex pairs that `float_width` cannot describe (BF16, C64,
    /// C128): the NaN rule is component-wise on this format.
    pub floats: Option<Floats>,
    /// The exact bytes of a second output (the I64 indices of a paired extremum), sharing the
    /// first output's shape.
    pub indices: Option<Vec<u8>>,
    /// The checks the flags above select (kept in step by every builder).
    checks: &'static [CheckKind],
}

impl Scenario {
    pub(super) fn new(
        identity: (String, &'static str),
        call: (Vec<Operand>, Vec<u8>),
        expectation: (Expect, bool),
    ) -> Self {
        let (name, dtype) = identity;
        let (operands, attributes) = call;
        let (expect, reference) = expectation;
        let reference = reference && matches!(expect, Expect::Value { .. });

        Self {
            name,
            dtype,
            operands,
            attributes,
            kind: if matches!(expect, Expect::Error { .. }) {
                ObligationKind::WorkspaceDivergence
            } else {
                ObligationKind::SupportedDomain
            },
            reference,
            checks: select_checks(&expect, reference, false, false),
            expect,
            invariance: false,
            dispatch_only: false,
            float_width: 0,
            floats: None,
            indices: None,
        }
    }

    /// The call publishes a second output of these exact bytes beside the first.
    pub(super) fn with_indices(mut self, indices: Vec<u8>) -> Self {
        self.indices = Some(indices);
        self
    }

    /// The result holds floats of `width` bytes (a NaN agrees with any NaN of the reference).
    pub(super) fn float_result(mut self, width: usize) -> Self {
        self.float_width = width;
        self
    }

    /// The result holds floats of any width, or complex pairs, compared component by component.
    pub(super) fn floats_result(mut self, floats: Floats) -> Self {
        self.float_width = floats.component_width();
        self.floats = Some(floats);
        self
    }

    pub(super) fn invariant(mut self) -> Self {
        self.invariance = true;
        self.restamp()
    }

    pub(super) fn dispatch(mut self) -> Self {
        self.dispatch_only = true;
        self.restamp()
    }

    /// An error row that LibTorch shares (an unsupported dtype pair): a supported domain,
    /// checked by the oracle only.
    pub(super) fn agrees(mut self) -> Self {
        self.kind = ObligationKind::SupportedDomain;
        self
    }

    /// An error row that LibTorch's recipe raises too (a zero divisor): the reference worker
    /// must fail with the same typed kind.
    pub(super) fn torch_error(mut self) -> Self {
        self.kind = ObligationKind::SupportedDomain;
        self.reference = true;
        self.restamp()
    }

    /// A row where the workspace contract differs from LibTorch's.
    pub(super) fn divergent(mut self) -> Self {
        self.kind = ObligationKind::WorkspaceDivergence;
        self
    }

    pub(super) fn checks(&self) -> &'static [CheckKind] {
        self.checks
    }

    fn restamp(mut self) -> Self {
        self.checks = select_checks(
            &self.expect,
            self.reference,
            self.invariance,
            self.dispatch_only,
        );
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn select_checks(
    expect: &Expect,
    reference: bool,
    invariance: bool,
    dispatch_only: bool,
) -> &'static [CheckKind] {
    match (expect, reference, invariance) {
        _ if dispatch_only => DISPATCH_CHECKS,
        (Expect::Error { .. }, _, false) => ERROR_CHECKS,
        (Expect::Error { .. }, _, true) => ERROR_INVARIANT,
        (_, true, false) => VALUE_REFERENCE,
        (_, true, true) => VALUE_REFERENCE_INVARIANT,
        (_, false, false) => VALUE_ORACLE,
        (_, false, true) => VALUE_ORACLE_INVARIANT,
    }
}

/// Whether the family's operation runs the integer kernels (the arithmetic and comparison
/// families); the others use the shared kernels of their operation.
pub(super) fn runs_integer_kernels(family: &str) -> bool {
    reduce::is_family(family)
        || scan::is_family(family)
        || contraction::is_family(family)
        || family == "causal_mask_int"
        || unary::is_family(family)
        || promoted::base(family).is_some()
        || binary::Op::of_family(family).is_some()
        || matches!(family, "pow_int" | "pow_scalar_int")
}

/// Whether a case is re-run once per registered kernel path.
pub(super) fn forces_path(case: &SeedCase) -> bool {
    if case
        .scenario
        .starts_with(super::cast_gradient_typed::SCENARIO_PREFIX)
        || case.family == "promote_int"
        || case.expected_error
        || case.checks == DISPATCH_CHECKS
        || case.checks.contains(&CheckKind::CanonicalInvariance)
    {
        return false;
    }

    if case.family == "contiguous_host" || case.scenario.starts_with("half_") {
        // The half materializer rows are `contiguous` calls like `contiguous_host`: a compact
        // source (packed, scalar, empty, a one-dimensional offset slice) returns its own handle
        // and never reaches the kernel, so only the strided views are forced.
        return ["transposed", "tiles", "expanded"]
            .iter()
            .any(|view| case.scenario.ends_with(view));
    }

    !case.scenario.contains("large") && !case.scenario.contains("multi_block")
}
