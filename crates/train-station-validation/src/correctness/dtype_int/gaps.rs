//! Catalog-derived gaps: unsupported integer, half and complex domains stay visible beside
//! implemented families.
use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::support_ledger::spec::{INTERNAL_OPERATIONS, NO_ATEN_COUNTERPART, OUTPUT_DOMAINS};

/// Dtype families whose gaps are recorded beside the integer ones.
const HALF_DTYPES: [&str; 2] = ["f16", "bf16"];
const COMPLEX_DTYPES: [&str; 2] = ["c64", "c128"];

pub(super) fn rows() -> Vec<LedgerRow> {
    gap_rows("dtype_int_gap", &HOST_DTYPES, refused_or_future)
}

/// Half-precision gaps: a pair LibTorch refuses is a reference gap, the rest is future work.
pub(in crate::correctness) fn half_rows() -> Vec<LedgerRow> {
    gap_rows("dtype_half_gap", &HALF_DTYPES, refused_or_future)
}

/// Complex gaps, classified as the half gaps are.
pub(in crate::correctness) fn complex_rows() -> Vec<LedgerRow> {
    gap_rows("dtype_complex_gap", &COMPLEX_DTYPES, refused_or_future)
}

fn refused_or_future(operation: &str, dtype: &str) -> ObligationKind {
    // The `lerp` ledger records its integer refusal separately from the probe tables:
    // `LerpKernel.cpp` dispatches only floating and complex types.
    if (operation == "lerp" && HOST_DTYPES.contains(&dtype))
        || libtorch_refuses(operation, dtype, false)
    {
        ObligationKind::ReferenceGap
    } else {
        ObligationKind::FutureGap
    }
}

/// One row per public operation whose domain omits one of `dtypes`. Internal operations
/// retain their named covering operation, and public compositions retain their output domain.
fn gap_rows(
    family: &'static str,
    dtypes: &[&str],
    kind_of: impl Fn(&str, &str) -> ObligationKind,
) -> Vec<LedgerRow> {
    let runtime = train_station::default_runtime().expect("built-in runtime");
    let mut rows = Vec::new();
    for name in dtypes {
        let identity = runtime
            .catalog()
            .dtypes()
            .iter()
            .find(|dtype| dtype.identity().name == *name)
            .expect("registered built-in dtype")
            .identity();

        for operation in runtime.catalog().operations() {
            let name = operation.identity().name;

            // Public wrappers promote Bool before the raw operation. Their source-dtype
            // obligations live in the integer and scalar-rhs families.
            if identity.name == "bool"
                && matches!(
                    name,
                    "square" | "clamp" | "fmod_scalar" | "remainder_scalar"
                )
            {
                continue;
            }

            if NO_ATEN_COUNTERPART.contains(&name)
                || INTERNAL_OPERATIONS
                    .iter()
                    .any(|(internal, _)| *internal == name)
                || OUTPUT_DOMAINS.iter().any(|(operation, dtypes)| {
                    *operation == name && dtypes.contains(&identity.name)
                })
            {
                continue;
            }

            if !operation.domain().dtypes.permits(identity) {
                rows.push(LedgerRow::new_typed(
                    (family, 0, name, "dtype_error", identity.name),
                    kind_of(name, identity.name),
                    (ReferenceNote::Unavailable, &[CheckKind::ExpectedError]),
                ));
            }
        }
    }

    rows
}

#[cfg(test)]
mod tests;
