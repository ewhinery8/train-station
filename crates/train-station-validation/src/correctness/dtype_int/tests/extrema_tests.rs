//! Exact checker sensitivity for the new integer and Bool extrema cells.

use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::worker::EncodedTensor;

#[test]
fn extrema_integer_and_bool_checkers_reject_a_bit_fault_in_every_dtype() {
    for family in ["maximum_int", "minimum_int"] {
        for dtype in super::super::structural::HOST_DTYPES {
            let expected = super::super::scenarios(family)
                .into_iter()
                .find_map(|scenario| match scenario.expect {
                    super::super::Expect::Value { shape, bytes }
                        if scenario.dtype == dtype && !bytes.is_empty() =>
                    {
                        Some(EncodedTensor::new(
                            shape.into_iter().map(|extent| extent as u64).collect(),
                            bytes,
                        ))
                    }
                    _ => None,
                })
                .unwrap();
            let expected_slice = std::slice::from_ref(&expected);
            assert_eq!(
                compare_values(expected_slice, expected_slice, ComparisonPolicy::I64).status(),
                CheckStatus::Pass
            );

            let mut bytes = expected.bytes().to_vec();
            bytes[0] ^= 1;
            let faulty = EncodedTensor::new(expected.shape().to_vec(), bytes);

            assert_eq!(
                compare_values(&[faulty], expected_slice, ComparisonPolicy::I64).status(),
                CheckStatus::Fail
            );
        }
    }
}

fn row(family: &str, dtype: &str, name: &str) -> super::super::Scenario {
    super::super::scenarios(family)
        .into_iter()
        .find(|scenario| scenario.dtype == dtype && scenario.name == format!("{dtype}_{name}"))
        .unwrap_or_else(|| panic!("{family} {dtype} {name}"))
}

fn bytes_of(scenario: &super::super::Scenario) -> &[u8] {
    match &scenario.expect {
        super::super::Expect::Value { bytes, .. } => bytes,
        super::super::Expect::Error { .. } => panic!("a value row"),
    }
}

#[test]
fn adjacent_wide_values_are_ordered_exactly_not_through_a_float() {
    let base = 1_i64 << 53;
    // The row holds 2^53 + 1, 2^53, 2^53 - 1, 2^53 + 1, then the negatives of those four.
    let least = (-(base + 1)).to_le_bytes();
    let greatest = (base + 1).to_le_bytes();

    assert_eq!(bytes_of(&row("min_int", "i64", "adjacent")), least);
    assert_eq!(bytes_of(&row("max_int", "i64", "adjacent")), greatest);
    assert_eq!(
        bytes_of(&row("argmin_int", "i64", "adjacent")),
        4_i64.to_le_bytes()
    );
    assert_eq!(
        bytes_of(&row("argmax_int", "i64", "adjacent")),
        0_i64.to_le_bytes()
    );

    // 2^100 ± 1 cannot survive a conversion to F64 either.
    let wide = (1_u128 << 100).to_le_bytes();
    assert_eq!(
        bytes_of(&row("max_int", "u128", "adjacent"))[..16],
        ((1_u128 << 100) + 1).to_le_bytes()
    );
    assert_ne!(bytes_of(&row("max_int", "u128", "adjacent"))[..16], wide);
}

#[test]
fn ties_name_the_first_winner_and_pairs_publish_both_outputs() {
    for dtype in super::super::structural::HOST_DTYPES {
        if dtype == "bool" {
            continue;
        }

        // The fixture is [greatest, least, greatest, least, least, greatest].
        for (family, first) in [("argmin_int", 1_i64), ("argmax_int", 0)] {
            assert_eq!(
                bytes_of(&row(family, dtype, "ties")),
                first.to_le_bytes(),
                "{family} {dtype}"
            );
        }

        for family in ["min_dim_int", "max_dim_int"] {
            let paired = row(family, dtype, "ties");
            let expected = if family == "min_dim_int" { 1_i64 } else { 0 };
            assert_eq!(paired.indices, Some(expected.to_le_bytes().to_vec()));
        }

        for family in ["min_int", "min_all_int", "argmin_int"] {
            assert!(row(family, dtype, "ties").indices.is_none(), "{family}");
        }
    }
}

#[test]
fn refused_dtypes_stay_reference_gaps_while_supported_ones_are_compared() {
    use crate::correctness::ObligationKind;

    for (family, dtype, gap) in [
        ("min_int", "i32", false),
        ("min_int", "bool", false),
        ("min_int", "u16", true),
        ("min_int", "i128", true),
        ("argmin_int", "bool", true),
        ("argmax_int", "i8", false),
        ("argmax_int", "u64", true),
        ("min_dim_int", "u8", false),
        ("max_dim_int", "u32", true),
        ("min_all_int", "bool", false),
        ("max_all_int", "u128", true),
    ] {
        for scenario in super::super::scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.dtype == dtype)
        {
            if gap {
                assert_eq!(
                    scenario.kind,
                    ObligationKind::ReferenceGap,
                    "{family} {dtype}"
                );
                assert!(!scenario.reference);
            } else if matches!(scenario.expect, super::super::Expect::Value { .. }) {
                assert_eq!(scenario.kind, ObligationKind::SupportedDomain);
                assert!(scenario.reference, "{family} {dtype} {}", scenario.name);
            }
        }
    }
}

#[test]
fn empty_domains_fail_and_zero_outputs_succeed_in_every_form() {
    use crate::correctness::dtype_int::Expect;
    use train_station::ErrorKind;

    for family in ["min_int", "argmax_int", "min_dim_int", "max_all_int"] {
        let empty = row(family, "i16", "empty");
        assert!(matches!(
            empty.expect,
            Expect::Error {
                kind: ErrorKind::Execution,
                ..
            }
        ));

        if family != "max_all_int" {
            assert!(matches!(
                row(family, "i16", "empty_domain").expect,
                Expect::Error {
                    kind: ErrorKind::Execution,
                    ..
                }
            ));
            assert_eq!(
                row(family, "i16", "zero_output").expect,
                Expect::Value {
                    shape: vec![0],
                    bytes: Vec::new()
                }
            );
        }
    }
}
