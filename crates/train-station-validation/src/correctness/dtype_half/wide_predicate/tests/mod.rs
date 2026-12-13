//! The wide predicate rows cover the 19 cells once each, state the component rule and reject a
//! planted fault.

use std::collections::{BTreeSet, HashSet};

use super::{Predicate, cases, ledger_rows, named, rows};
use crate::correctness::{CheckStatus, ComparisonPolicy, ObligationKind, compare_values};
use crate::worker::EncodedTensor;

#[test]
fn every_declared_cell_has_rows_cases_and_unique_obligations() {
    let ledger = ledger_rows();
    let cells: BTreeSet<_> = ledger
        .iter()
        .map(|row| (row.family().to_string(), row.dtype().to_string()))
        .collect();

    // `eq` and `ne` on two complex dtypes, three classifications on five dtypes.
    assert_eq!(cells.len(), 2 * 2 + 3 * 5);
    // Eight binary and six unary fixtures per cell, plus four raw fixtures per half cell.
    assert_eq!(ledger.len(), 4 * 8 + 15 * 6 + 6 * 4);
    assert!(ledger.iter().all(|row| {
        row.derivative_order() == 0 && row.kind() == ObligationKind::SupportedDomain
    }));

    let ids: HashSet<_> = ledger.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), ledger.len());

    let mut total = 0;
    for predicate in Predicate::ALL {
        let family_cases = cases(predicate.family());
        total += family_cases.len();
        for case in &family_cases {
            assert_eq!(case.family, predicate.family());
            assert_eq!(case.obligation_ids.len(), 1);
            assert!(ids.contains(case.obligation_ids[0].as_str()));
            assert!(case.scenario.starts_with(super::PREFIX));
            assert!(named(&case.scenario).is_some());
        }
    }
    assert_eq!(total, ledger.len());
    assert!(cases("add").is_empty());
}

#[test]
fn complex_comparison_reads_both_parts_and_nan_is_unequal() {
    let nan = f64::NAN;
    let equal = |left, right| Predicate::Eq.holds(left, right);
    let different = |left, right| Predicate::Ne.holds(left, right);

    assert!(equal((0.0, -0.0), (-0.0, 0.0)));
    assert!(!different((0.0, -0.0), (-0.0, 0.0)));
    assert!(!equal((1.0, 2.0), (1.0, 3.0)));
    assert!(different((1.0, 2.0), (1.0, 3.0)));
    assert!(!equal((nan, 0.0), (nan, 0.0)));
    assert!(different((nan, 0.0), (nan, 0.0)));
    assert!(!equal((0.0, nan), (0.0, nan)));
    assert!(different((0.0, nan), (0.0, nan)));
    assert!(equal((f64::INFINITY, 1.0), (f64::INFINITY, 1.0)));
    assert!(!equal((f64::INFINITY, 1.0), (f64::NEG_INFINITY, 1.0)));
}

#[test]
fn classification_reads_either_part_and_the_stored_dtype() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);

    assert!(Predicate::IsNan.holds((0.0, nan), (0.0, 0.0)));
    assert!(!Predicate::IsNan.holds((inf, 1.0), (0.0, 0.0)));
    assert!(Predicate::IsInf.holds((1.0, -inf), (0.0, 0.0)));
    assert!(!Predicate::IsInf.holds((nan, 1.0), (0.0, 0.0)));
    assert!(Predicate::IsFinite.holds((1.0, -0.0), (0.0, 0.0)));
    assert!(!Predicate::IsFinite.holds((1.0, nan), (0.0, 0.0)));
    assert!(!Predicate::IsFinite.holds((inf, 0.0), (0.0, 0.0)));

    // 70000 and 1e300 are stored as infinity by F16, BF16 (1e300 only) and C64.
    let flag = |scenario: &str| {
        named(scenario)
            .expect("a registered row")
            .expected()
            .bytes()
            .to_vec()
    };
    let f16 = flag("wide_predicate_isinf_f16_special");
    let f64_row = flag("wide_predicate_isinf_f64_special");
    // Pool order: 0, -0, 1, -2.5, NaN, inf, -inf, 1e300, 65504, 70000, 1e-310.
    assert_eq!(f64_row, [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]);
    assert_eq!(f16, [0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0]);
}

#[test]
fn views_and_broadcast_keep_logical_values_and_shapes() {
    let row = |name: &str| named(name).expect("a registered row");

    let broadcast = row("wide_predicate_eq_c128_broadcast");
    assert_eq!(broadcast.expected().shape(), [4, 3]);
    assert_eq!(broadcast.expected().bytes().len(), 12);

    let empty = row("wide_predicate_ne_c64_empty");
    assert_eq!(empty.expected().shape(), [0, 3]);
    assert!(empty.expected().bytes().is_empty());

    let expanded = row("wide_predicate_isfinite_bf16_expanded");
    assert_eq!(expanded.expected().shape(), [4, 5]);
    // Rows of an expanded operand repeat.
    let bytes = expanded.expected().bytes();
    assert_eq!(bytes[..5], bytes[5..10]);
    assert_eq!(bytes[..5], bytes[15..20]);

    let transposed = row("wide_predicate_isnan_c64_transposed");
    assert_eq!(transposed.expected().shape(), [4, 3]);
    assert_eq!(rows().len(), 4 * 8 + 15 * 6 + 6 * 4);
}

#[test]
fn raw_half_payloads_subnormals_and_views_preserve_bits_and_flags() {
    for (dtype, pool) in [
        (
            "f16",
            [
                0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7c00, 0xfc00, 0x7c01,
                0xfc01, 0x7e15, 0xfe2a, 0x7fff, 0xffff,
            ],
        ),
        (
            "bf16",
            [
                0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x7f80, 0xff80, 0x7f81,
                0xff81, 0x7fd5, 0xffea, 0x7fff, 0xffff,
            ],
        ),
    ] {
        for (predicate, flags) in [
            ("isnan", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
            ("isinf", [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]),
            ("isfinite", [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        ] {
            for layout in ["tail_33", "offset", "transposed", "expanded"] {
                let scenario = format!("wide_predicate_{predicate}_{dtype}_raw_half_{layout}");
                let row = named(&scenario).expect("a registered raw half fixture");
                let tensor = &row.fixture.tensors()[0];
                let storage = row.fixture.bases()[0].bytes();
                let count = if layout == "expanded" { 48 } else { 33 };
                assert_eq!(row.expected().bytes().len(), count);

                for index in 0..count {
                    let pool_index = if layout == "expanded" {
                        index % 16
                    } else {
                        (index + 10) % 16
                    };
                    let displacement = if tensor.shape().len() == 1 {
                        index as isize * tensor.byte_strides()[0]
                    } else {
                        (index / tensor.shape()[1]) as isize * tensor.byte_strides()[0]
                            + (index % tensor.shape()[1]) as isize * tensor.byte_strides()[1]
                    };
                    let offset = (tensor.byte_offset() as isize + displacement) as usize;
                    let actual = u16::from_le_bytes([storage[offset], storage[offset + 1]]);

                    assert_eq!(actual, pool[pool_index], "{scenario}, element {index}");
                    assert_eq!(
                        row.expected().bytes()[index],
                        flags[pool_index],
                        "{scenario}, element {index}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_checker_rejects_a_flipped_flag() {
    for scenario in [
        "wide_predicate_eq_c64_same",
        "wide_predicate_eq_c128_same",
        "wide_predicate_ne_c64_same",
        "wide_predicate_ne_c128_same",
        "wide_predicate_isnan_f16_raw_half_tail_33",
        "wide_predicate_isinf_f16_raw_half_tail_33",
        "wide_predicate_isfinite_f16_raw_half_tail_33",
        "wide_predicate_isnan_bf16_raw_half_tail_33",
        "wide_predicate_isinf_bf16_raw_half_tail_33",
        "wide_predicate_isfinite_bf16_raw_half_tail_33",
    ] {
        let row = named(scenario).expect("a registered row");
        let correct = [EncodedTensor::new(
            row.expected().shape().to_vec(),
            row.expected().bytes().to_vec(),
        )];
        let mut bytes = row.expected().bytes().to_vec();
        bytes[0] ^= 1;
        let flipped = [EncodedTensor::new(row.expected().shape().to_vec(), bytes)];

        let accepted = compare_values(
            &correct,
            std::slice::from_ref(row.expected()),
            ComparisonPolicy::BOOL,
        );
        let rejected = compare_values(
            &flipped,
            std::slice::from_ref(row.expected()),
            ComparisonPolicy::BOOL,
        );

        assert_eq!(accepted.status(), CheckStatus::Pass);
        assert_ne!(rejected.status(), CheckStatus::Pass);
    }
}
