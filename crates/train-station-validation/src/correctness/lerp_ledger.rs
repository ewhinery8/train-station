//! `lerp` shipping cells.
//!
//! Float and complex dtypes carry a forward cell and a VJP cell. Integer and Bool tensors are
//! reference gaps: LibTorch's CPU kernel dispatches only floating and complex types.

use super::shipping::{DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS};
use super::{LedgerRow, ObligationKind, ReferenceNote};

const PATH: &str = "lerp_cpu_scalar";

/// F32 scenario rows plus one cell per remaining dtype.
pub(in crate::correctness) fn push_rows(rows: &mut Vec<LedgerRow>) {
    for scenario in ["contiguous", "broadcast", "empty"] {
        rows.push(supported((0, scenario, "f32"), FORWARD_CHECKS));
        rows.push(supported((1, scenario, "f32"), VJP_CHECKS));
    }
    for scenario in ["signed_zero", "nan_inf"] {
        rows.push(supported((0, scenario, "f32"), FORWARD_CHECKS));
    }
    rows.push(LedgerRow::new(
        ("lerp", 0, PATH, "invalid_broadcast"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, ERROR_CHECKS),
    ));
    rows.push(LedgerRow::new(
        ("lerp", 0, PATH, "automatic"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, DISPATCH_CHECKS),
    ));
    for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
        rows.push(supported((0, "domain", dtype), FORWARD_CHECKS));
        rows.push(supported((1, "domain", dtype), VJP_CHECKS));
    }
    for dtype in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        rows.push(LedgerRow::new_typed(
            ("lerp", 0, PATH, "libtorch_absent", dtype),
            ObligationKind::ReferenceGap,
            (ReferenceNote::Unavailable, ERROR_CHECKS),
        ));
    }
}

fn supported(
    identity: (u32, &str, &'static str),
    checks: &'static [super::CheckKind],
) -> LedgerRow {
    let (order, scenario, dtype) = identity;
    LedgerRow::new_typed(
        ("lerp", order, PATH, scenario, dtype),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    )
}
