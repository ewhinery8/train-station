use super::*;

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("{name}"))
}

/// The error index of each planted rejection, worked out by hand from the broadcast of
/// `[2,1,3,1,2,1,1,1,1]` against `[1,2,1,1,2,1,1,1,3]` (result `[2,2,3,1,2,1,1,1,3]`): the
/// divisor zeros at elements 3 and 7 fail at results 3 and 19 and the lowest is reported;
/// the `MIN / -1` pair shares one logical position, 47, in storage elements 9 and 5.
#[test]
fn a_quotient_rejection_names_the_lowest_logical_position_of_the_broadcast_result() {
    let rows = rows(Op::DivTrunc, "i32");

    for (name, expected) in [
        ("i32_rank9_zero_divisor", 3),
        ("i32_rank9_min_over_minus_one", 47),
    ] {
        match &named(&rows, name).expect {
            Expect::Error { kind, index } => {
                assert_eq!(*kind, ErrorKind::Execution, "{name}");
                assert_eq!(*index, Some(expected), "{name}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }

    assert!(matches!(
        &named(&rows, "i32_rank9").expect,
        Expect::Value { .. }
    ));
}

/// An unsigned dtype has no `MIN / -1`, and Bool has no quotient to reject.
#[test]
fn unsigned_and_bool_dtypes_have_only_the_rows_they_can_reject() {
    let unsigned = rows(Op::DivTrunc, "u8");
    assert!(
        unsigned
            .iter()
            .any(|row| row.name == "u8_rank9_zero_divisor")
    );
    assert!(
        unsigned
            .iter()
            .all(|row| row.name != "u8_rank9_min_over_minus_one")
    );

    let boolean = rows(Op::DivTrunc, "bool");
    assert!(boolean.iter().all(|row| !row.name.contains("rank9_zero")));
}

#[test]
fn floor_remainder_rejects_the_lowest_zero_but_accepts_minimum_over_minus_one() {
    let rows = rows(Op::FloorRem, "i32");
    assert!(matches!(
        named(&rows, "i32_rank9_zero_divisor").expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(3)
        }
    ));

    let Expect::Value { shape, bytes } = &named(&rows, "i32_rank9_min_over_minus_one").expect
    else {
        panic!("MIN % -1 is a value");
    };
    assert_eq!(shape, &[2, 2, 3, 1, 2, 1, 1, 1, 3]);
    assert_eq!(bytes.len(), 72 * 4);
    assert_eq!(&bytes[47 * 4..48 * 4], &[0; 4]);

    for dtype in ["u8", "bool"] {
        let rows = super::rows(Op::FloorRem, dtype);
        assert!(
            rows.iter()
                .all(|row| !row.name.ends_with("min_over_minus_one"))
        );
    }
}

/// `MIN / -1` wraps to `MIN` under floor division (the approved integer contract), so only
/// the zero divisor is rejected, at the lowest logical position of the broadcast result.
#[test]
fn div_floor_rejects_the_lowest_zero_and_wraps_minimum_over_minus_one() {
    for dtype in super::super::structural::HOST_DTYPES {
        let rows = rows(Op::DivFloor, dtype);

        if dtype == "bool" {
            assert!(rows.iter().all(|row| !row.name.contains("rank9_zero")));
            continue;
        }

        assert!(matches!(
            named(&rows, &format!("{dtype}_rank9_zero_divisor")).expect,
            Expect::Error {
                kind: ErrorKind::Execution,
                index: Some(3)
            }
        ));

        let spec = numeric(dtype).int_spec().unwrap();
        if !spec.signed {
            assert!(
                rows.iter()
                    .all(|row| !row.name.ends_with("min_over_minus_one"))
            );
            continue;
        }

        let Expect::Value { shape, bytes } =
            &named(&rows, &format!("{dtype}_rank9_min_over_minus_one")).expect
        else {
            panic!("MIN / -1 wraps to a value");
        };

        assert_eq!(shape, &[2, 2, 3, 1, 2, 1, 1, 1, 3]);
        let width = numeric(dtype).width();
        let minimum = Wide::min_of(spec).to_bytes(spec);
        assert_eq!(bytes.len(), 72 * width);
        assert_eq!(&bytes[47 * width..48 * width], minimum.as_slice());
    }
}

#[test]
fn fmod_rejects_the_lowest_zero_but_accepts_minimum_over_minus_one() {
    for dtype in super::super::structural::HOST_DTYPES {
        let rows = rows(Op::Rem, dtype);

        if dtype == "bool" {
            assert!(rows.iter().all(|row| !row.name.contains("rank9_zero")));
            continue;
        }

        assert!(matches!(
            named(&rows, &format!("{dtype}_rank9_zero_divisor")).expect,
            Expect::Error {
                kind: ErrorKind::Execution,
                index: Some(3)
            }
        ));

        let spec = numeric(dtype).int_spec().unwrap();
        if !spec.signed {
            assert!(
                rows.iter()
                    .all(|row| !row.name.ends_with("min_over_minus_one"))
            );
            continue;
        }

        let Expect::Value { shape, bytes } =
            &named(&rows, &format!("{dtype}_rank9_min_over_minus_one")).expect
        else {
            panic!("MIN % -1 is a value");
        };

        assert_eq!(shape, &[2, 2, 3, 1, 2, 1, 1, 1, 3]);
        let width = numeric(dtype).width();
        assert_eq!(bytes.len(), 72 * width);
        assert!(bytes[47 * width..48 * width].iter().all(|byte| *byte == 0));
    }
}
