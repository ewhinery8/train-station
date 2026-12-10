//! The case and ledger set covers every half `div_trunc` fixture once, classifies each against
//! the capability, and the execute gate rejects planted faults.

use std::collections::HashSet;

use super::{Disposition, accepted, cases, fixtures, ledger_rows, named};
use crate::correctness::execute::half_quotient::exact;
use crate::correctness::{CheckKind, CheckStatus, ObligationKind};
use crate::worker::EncodedTensor;

#[test]
fn half_quotient_cases_discharge_one_obligation_per_fixture() {
    let rows = ledger_rows();
    let cases = cases();
    assert_eq!(rows.len(), 358);
    assert_eq!(cases.len(), 358);

    let row_ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(row_ids.len(), 358);

    for case in &cases {
        assert_eq!(case.family, "div_trunc");
        assert_eq!(case.path, "div_trunc_cpu_scalar");
        assert_eq!(case.contract.name(), "div_trunc");
        assert!(!case.gap && case.force_path.is_none());
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character)),
            "{} must be a safe artifact name",
            case.case_id
        );
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(row_ids.contains(case.obligation_ids[0].as_str()));
        assert!(named(&case.scenario).is_some());
    }

    for dtype in ["f16", "bf16"] {
        assert!(
            rows.iter()
                .any(|row| row.kind() == ObligationKind::SupportedDomain && row.dtype() == dtype)
        );
        assert!(
            rows.iter().any(
                |row| row.kind() == ObligationKind::WorkspaceDivergence && row.dtype() == dtype
            )
        );
    }
}

#[test]
fn half_quotient_checks_follow_the_capability_classification() {
    let count = |disposition: Disposition| {
        fixtures()
            .iter()
            .filter(|fixture| Disposition::of(fixture) == disposition)
            .count()
    };

    // Since the single-round switch all 358 cells return a half: the 154 formerly promoted pairs
    // and the
    // 204 common-half cells. Native parity / native disagreement / independent only (the I128/U128
    // cells and the zero-stride divisor views the native harness materializes).
    assert_eq!(
        (
            count(Disposition::NativeParity),
            count(Disposition::NativeDisagreement),
            count(Disposition::Independent),
        ),
        EXPECTED_DISPOSITIONS
    );

    // The only native disagreements are the BF16 I64/U64 exact integer midpoints, where LibTorch's
    // F32 staging rounds twice and the core rounds once.
    for fixture in fixtures()
        .iter()
        .filter(|fixture| Disposition::of(fixture) == Disposition::NativeDisagreement)
    {
        assert!(
            fixture.name.ends_with("_i64_bf16_exact_integer_midpoint")
                || fixture.name.ends_with("_u64_bf16_exact_integer_midpoint"),
            "{}",
            fixture.name
        );
    }

    for case in cases() {
        let fixture = named(&case.scenario).unwrap();
        let wanted: &[CheckKind] = match Disposition::of(fixture) {
            Disposition::NativeParity => &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ],
            Disposition::NativeDisagreement | Disposition::Independent => {
                &[CheckKind::AccuracyOracle]
            }
        };
        assert_eq!(case.checks, wanted, "{}", case.case_id);
    }
}

const EXPECTED_DISPOSITIONS: (usize, usize, usize) = (314, 2, 42);

#[test]
fn half_quotient_exact_gate_rejects_value_shape_dtype_and_arity_faults() {
    let mut faults = 0;
    for fixture in fixtures() {
        let expected = accepted(fixture);
        let pass = exact(expected, fixture.half, std::slice::from_ref(expected));
        assert_eq!(pass.0, CheckStatus::Pass, "{}", fixture.name);

        if !expected.bytes().is_empty() {
            // Flip a sign bit of the last element; a NaN payload change is no fault, so only
            // elements that are not NaN count (the checker's own rule).
            let mut bytes = expected.bytes().to_vec();
            let last = bytes.len() - 1;
            bytes[last] ^= 0x80;
            let flipped = EncodedTensor::new(expected.shape().to_vec(), bytes);
            let score = exact(expected, fixture.half, &[flipped]);
            if score.0 == CheckStatus::Pass {
                // Only a NaN last element may tolerate the flip.
                let tail = &expected.bytes()[expected.bytes().len() - 2..];
                assert!(is_nan(tail, fixture.half), "{}", fixture.name);
            } else {
                faults += 1;
            }
        }

        let mut shape = expected.shape().to_vec();
        shape.push(1);
        let reshaped = EncodedTensor::new(shape, expected.bytes().to_vec());
        assert_eq!(
            exact(expected, fixture.half, &[reshaped]).0,
            CheckStatus::Fail,
            "{}",
            fixture.name
        );
        assert_eq!(
            exact(expected, fixture.half, &[]).0,
            CheckStatus::Fail,
            "{}",
            fixture.name
        );
        faults += 2;

        // A half cell answered with the pre-switch F32 promotion is a dtype fault.
        if !expected.bytes().is_empty() {
            let resized = [expected.bytes(), expected.bytes()].concat();
            let wrong = EncodedTensor::new(expected.shape().to_vec(), resized);
            assert_eq!(
                exact(expected, fixture.half, &[wrong]).0,
                CheckStatus::Fail,
                "{}",
                fixture.name
            );
            faults += 1;
        }
    }

    assert!(faults > 1000, "{faults}");
}

fn is_nan(bytes: &[u8], half: &str) -> bool {
    let bits = u16::from_le_bytes(bytes.try_into().unwrap());
    let (exponent, mantissa) = if half == "bf16" {
        (bits & 0x7f80 == 0x7f80, bits & 0x007f != 0)
    } else {
        (bits & 0x7c00 == 0x7c00, bits & 0x03ff != 0)
    };

    exponent && mantissa
}
