//! Exact integer functional fmod rows and their typed failure contracts.

use std::collections::HashSet;

use train_station::ErrorKind;

use super::super::binary::{self, Op};
use super::super::structural::HOST_DTYPES;
use super::super::{Expect, family_cases};
use crate::correctness::dtype_int::tests::{failing_index, run};
use crate::correctness::oracle::int_cast::numeric;

#[test]
fn every_integer_extent_has_one_case_and_the_independent_exact_core_result() {
    let cases = family_cases("fmod_int").unwrap();
    let scenarios = super::super::scenarios("fmod_int");
    // 872 operand rows plus the existing observed automatic-dispatch case.
    assert_eq!(cases.len(), 873);
    assert_eq!(cases.len(), scenarios.len());
    let mut names = HashSet::new();
    let (mut values, mut shapes, mut zeros) = (0, 0, 0);
    for (case, scenario) in cases.iter().zip(&scenarios) {
        assert!(names.insert(&case.case_id), "{}", case.case_id);
        let name = &case.scenario;
        assert_eq!(name, &scenario.name);
        if !HOST_DTYPES.contains(&scenario.dtype)
            || scenario.float_width != 0
            || scenario.floats.is_some()
        {
            continue;
        }
        let extent = name.contains("rank9")
            || name.contains("empty_")
            || name.ends_with("invalid_broadcast")
            || name.ends_with("invalid_team");
        if !extent {
            continue;
        }
        let expected = &scenario.expect;
        assert_eq!(case.derivative_order, 0);
        match (expected, run(case)) {
            (Expect::Value { bytes, .. }, Ok(actual)) => {
                assert_eq!(&actual, bytes, "{name}");
                values += 1;
            }
            (Expect::Error { kind, index }, Err(error)) => {
                assert_eq!(error.operation_kind(), Some(*kind), "{name}: {error}");
                if *kind == ErrorKind::Shape {
                    assert_eq!(*index, None);
                    shapes += 1;
                } else {
                    assert_eq!(*kind, ErrorKind::Execution);
                    assert_eq!(*index, Some(3));
                    assert_eq!(failing_index(error.message()), *index, "{name}");
                    zeros += 1;
                }
            }
            (expected, actual) => panic!("{name}: {actual:?} where {expected:?}"),
        }
    }
    assert_eq!((values, shapes, zeros), (55, 20, 10));
}

#[test]
fn extents_keep_supported_native_and_wide_reference_gaps_explicit() {
    let rows = binary::family(Op::Rem);
    for dtype in HOST_DTYPES {
        let own: Vec<_> = rows
            .iter()
            .filter(|row| row.name.starts_with(&format!("{dtype}_")))
            .collect();
        assert!(!own.is_empty(), "{dtype}");
        if dtype == "bool" {
            let refusal = own
                .iter()
                .find(|row| row.name == "bool_bool_operands")
                .unwrap();
            assert_eq!(
                refusal.expect,
                Expect::Error {
                    kind: ErrorKind::Dtype,
                    index: None
                }
            );
            continue;
        }
        let rank = own
            .iter()
            .find(|row| row.name == format!("{dtype}_rank9"))
            .unwrap();
        assert!(matches!(rank.expect, Expect::Value { .. }));
        assert_eq!(
            rank.reference,
            matches!(dtype, "i8" | "u8" | "i16" | "i32" | "i64")
        );
        let minimum = own
            .iter()
            .filter(|row| row.name.ends_with("rank9_min_over_minus_one"))
            .count();
        assert_eq!(
            minimum,
            usize::from(numeric(dtype).int_spec().unwrap().signed)
        );
    }
}
