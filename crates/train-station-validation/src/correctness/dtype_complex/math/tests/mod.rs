//! Exact exponent identities cover extreme logarithms independently of the dyadic-grid oracle.

use std::f64::consts::{LN_2, LN_10, PI};

use crate::correctness::dtype_complex::math::{judge, rule, scenario};
use crate::correctness::dtype_complex::{encode, input};
use crate::correctness::{CheckKind, CheckStatus, ObligationKind, shipping_ledger};
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor};

const UNARY_A: [&str; 12] = [
    "neg",
    "abs",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
];

#[test]
fn unary_a_ledger_keeps_both_widths_and_seeded_oracle_obligations() {
    let ledger = shipping_ledger();
    for family in UNARY_A {
        for dtype in ["c64", "c128"] {
            assert!(!ledger.rows().iter().any(|row| {
                row.family() == "dtype_complex_gap" && row.path() == family && row.dtype() == dtype
            }));
            for order in [0, 1] {
                let rows: Vec<_> = ledger
                    .rows()
                    .iter()
                    .filter(|row| {
                        row.family() == family
                            && row.dtype() == dtype
                            && row.derivative_order() == order
                    })
                    .collect();
                assert!(rows.len() >= 6, "{family}/{dtype}/{order}");

                for row in rows {
                    assert_eq!(row.kind(), ObligationKind::SupportedDomain);

                    let required: &[CheckKind] = if order == 0 {
                        &[CheckKind::ForwardValues, CheckKind::AccuracyOracle]
                    } else {
                        &[
                            CheckKind::Vjp,
                            CheckKind::GradientState,
                            CheckKind::GradientOracle,
                        ]
                    };

                    for check in required {
                        assert!(row.checks().contains(check), "{}: {check:?}", row.id());
                    }
                }
            }
        }
    }
}

#[test]
fn extreme_logarithms_and_checker_faults_use_independent_exponent_identities() {
    let registry = CandidateRegistry::seed().unwrap();

    // For equal powers of two, ln|z| = (exponent + 1/2) ln2. MAX also has
    // significand 1 - 2^-53. No hypot or library complex helper enters the expectation.
    for (magnitude, logarithm) in [
        (f64::MAX, 1024.5 * LN_2 + (-f64::EPSILON / 2.0).ln_1p()),
        (f64::from_bits(1), -1073.5 * LN_2),
        (f64::from_bits(2), -1072.5 * LN_2),
        (f64::MIN_POSITIVE / 2.0, -1022.5 * LN_2),
    ] {
        for real_sign in [-1.0, 1.0] {
            for imaginary_sign in [-1.0, 1.0] {
                let point = (real_sign * magnitude, imaginary_sign * magnitude);
                let argument = imaginary_sign
                    * if real_sign < 0.0 {
                        3.0 * PI / 4.0
                    } else {
                        PI / 4.0
                    };

                for (family, divisor) in [
                    ("log", 1.0),
                    ("log2", LN_2),
                    ("log10", LN_10),
                    ("log1p", 1.0),
                ] {
                    // At MAX, adding one is absorbed; tiny log1p is covered by the dyadic grid.
                    if family == "log1p" && magnitude != f64::MAX {
                        continue;
                    }

                    // Only comparison metadata comes from the ordinary grid scenario builder.
                    let row = scenario(family, false, "extreme_exponent", &[], false);
                    let (storage, tensor) = input("left", &[point], &[1], false, false);
                    let inputs = crate::Fixture::new(vec![storage], vec![tensor])
                        .import()
                        .unwrap();

                    let outputs = registry
                        .invoke(CandidateCall {
                            name: family,
                            version: "1.0.0",
                            attributes: &[],
                            inputs: &inputs,
                        })
                        .unwrap();

                    let actual = EncodedTensor::new(
                        vec![1],
                        crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap(),
                    );

                    let expected =
                        encode(&[(logarithm / divisor, argument / divisor)], &[1], false);
                    let comparison = rule(family, 0, &row, false);

                    assert_eq!(
                        judge(comparison, &actual, &expected, false).0,
                        CheckStatus::Pass,
                        "{family}/{point:?}"
                    );

                    for fault in [f64::INFINITY, logarithm / divisor + 1.0] {
                        let corrupted = encode(&[(fault, argument / divisor)], &[1], false);
                        assert_eq!(
                            judge(comparison, &corrupted, &expected, false).0,
                            CheckStatus::Fail
                        );
                    }
                }
            }
        }
    }
}
