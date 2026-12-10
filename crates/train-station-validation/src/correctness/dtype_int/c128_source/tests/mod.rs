//! Tests of the C128-source table of `cast_int`: rows and rejection reasons,
//! hand-computed expectations, and equality with the library in process and through a
//! candidate worker. The planted faults are in `c128_source::faults`.

pub(super) mod faults;

use train_station::ErrorKind;

use super::super::cast::{pairs, scenario};
use super::super::half_source::targets;
use super::super::tests::{failing_index, run};
use super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use super::{LAYOUT_PAIRS, c128_element, c128_integer, scenarios};
use crate::correctness::dtype_int::tests::c64_source_tests::named;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c128::C128;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn lowest_index(row: &Scenario) -> Option<usize> {
    match row.expect {
        Expect::Error { index, .. } => index,
        Expect::Value { .. } => None,
    }
}

/// The shipped tables keep their pairs, promotion rows and F16, BF16 and C64 rows, and carry the
/// C128 source as the last rows of `cast_int`: 154 ordered pairs, 78 promotion rows, the 233 + 97,
/// 269 + 97 and 271 + 98 shipped rows of the other sources and the 291 + 98 `c128` rows that
/// follow them, equal to the two tables in order.
#[test]
fn the_shipped_tables_carry_the_c128_rows_and_nothing_else_changed() {
    assert!(
        pairs().count() == 154
            && pairs().all(|(from, to)| from.name != "c128" && to.name != "c128")
    );

    let promotion = shipped_scenarios("promote_int");
    assert!(promotion.len() == 78 && promotion.iter().all(|row| row.dtype != "c128"));
    let casts = shipped_scenarios("cast_int");
    let shipped: Vec<_> = casts
        .iter()
        .filter(|row| row.dtype == "c128")
        .map(|row| &row.name)
        .collect();
    let tables: Vec<_> = scenarios()
        .into_iter()
        .chain(super::float::scenarios())
        .map(|row| row.name)
        .collect();

    assert_eq!(shipped.len(), 291 + 98);
    assert!(shipped.into_iter().eq(tables.iter()));
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "f16").count(),
        233 + 97
    );
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "bf16").count(),
        269 + 97
    );
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "c64").count(),
        271 + 98
    );
}

/// Bit patterns of each component and the values they mean, read through `f64::from_bits`: the
/// vector is not derived from the oracle's decoder.
#[test]
fn the_boundary_vector_pairs_each_real_edge_with_every_imaginary_part() {
    let vector = super::super::values::boundary("c128");
    assert!(vector.iter().all(|element| element.len() == 16));
    let distinct: std::collections::HashSet<_> = vector.iter().collect();
    assert_eq!(distinct.len(), vector.len());

    let component = |element: &Vec<u8>, part: usize| {
        f64::from_bits(u64::from_le_bytes(
            element[part * 8..part * 8 + 8].try_into().unwrap(),
        ))
    };
    let has = |real: f64, imaginary: f64| {
        vector.iter().any(|element| {
            component(element, 0).to_bits() == real.to_bits()
                && component(element, 1).to_bits() == imaginary.to_bits()
        })
    };

    // Each integer-range edge of the real part, including the ones only an F64 holds, against
    // every kind of imaginary part.
    let edges = [
        0.0f64,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        127.5,
        128.0,
        -128.9,
        255.5,
        256.0,
        2f64.powi(31),
        -(2f64.powi(31)),
        4_503_599_627_370_495.5,
        2f64.powi(53),
        9_007_199_254_740_994.0,
        9_223_372_036_854_774_784.0,
        2f64.powi(63),
        -(2f64.powi(63)),
        2f64.powi(64),
        2f64.powi(127),
        -(2f64.powi(127)),
        2f64.powi(128),
        1e300,
        -1e300,
        f64::MAX,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let imaginary_parts = [
        0.0f64,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::from_bits(1),
        1e300,
    ];

    for real in edges {
        for imaginary in imaginary_parts {
            assert!(has(real, imaginary), "{real} {imaginary}");
        }
    }

    // The pairs Bool reads together: a zero, a one and a fraction beside a nonzero part.
    for (real, imaginary) in [
        (0.0f64, 1.0f64),
        (1.0, 1.0),
        (1.0, 0.0),
        (1.0, -0.0),
        (0.5, 0.0),
        (0.0, 0.5),
        (-1.0, 0.0),
        (2.0, 0.0),
        (f64::NAN, 0.0),
        (0.0, f64::NAN),
        (f64::from_bits(1), 0.0),
        (0.0, f64::from_bits(1)),
        (-0.0, -0.0),
        (f64::INFINITY, f64::NEG_INFINITY),
    ] {
        assert!(has(real, imaginary), "{real} {imaginary}");
    }

    assert_eq!(
        c128_integer(0),
        [
            0.0f64.to_bits().to_le_bytes(),
            0x7FF8_0000_0000_0000u64.to_le_bytes()
        ]
        .concat()
    );
    assert_eq!(
        c128_integer(99)[..8],
        99.0f64.to_le_bytes(),
        "an ordinary element is the integer and a NaN"
    );
    assert!(f64::from_le_bytes(c128_integer(5)[8..].try_into().unwrap()).is_nan());
    assert_eq!(
        c128_element(1, 2),
        [1u64.to_le_bytes(), 2u64.to_le_bytes()].concat()
    );
}

/// Every target and mode has its boundary row, every failing one its valid subset and one
/// single-element row per rejection reason: no silent pair drop.
#[test]
fn every_target_and_mode_has_its_rows_and_every_rejection_reason() {
    let rows = scenarios();
    assert_eq!(targets().count(), 11);

    for to in targets() {
        for mode in Mode::ALL {
            let stem = format!("c128_{}_{}", to.name, mode.name());
            let own = named(&rows, &stem);
            assert_eq!(own.dtype, "c128");
            if matches!(own.expect, Expect::Error { .. }) {
                assert!(
                    rows.iter().any(|row| row.name == format!("{stem}_valid")),
                    "{stem}"
                );
                assert!(
                    rows.iter()
                        .any(|row| row.name.starts_with(&format!("{stem}_reject_"))),
                    "{stem}"
                );
            }
        }
    }

    for reason in [
        "nan",
        "positive_infinity",
        "negative_infinity",
        "fraction",
        "above_range",
        "below_range",
    ] {
        named(&rows, &format!("c128_i8_exact_reject_{reason}"));
    }

    for reason in [
        "nan",
        "positive_infinity",
        "negative_infinity",
        "above_range",
        "below_range",
    ] {
        named(&rows, &format!("c128_u8_truncate_reject_{reason}"));
    }

    // The 128-bit targets reject from both sides: an F64 reaches 2^128 and beyond, so U128 has
    // an above-range row that a C64 source does not.
    for reason in ["above_range", "below_range"] {
        for target in ["i128", "u128"] {
            named(&rows, &format!("c128_{target}_exact_reject_{reason}"));
            named(&rows, &format!("c128_{target}_truncate_reject_{reason}"));
        }
    }
    named(&rows, "c128_bool_exact_reject_not_boolean");

    // Saturate converts every real part, a NaN to zero, whatever the imaginary part: its rows
    // to the integers are all values.
    assert!(
        rows.iter()
            .filter(|row| row.name.contains("_saturate") && !row.name.starts_with("c128_bool"))
            .all(|row| matches!(row.expect, Expect::Value { .. }))
    );

    let distinct: std::collections::HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(distinct.len(), rows.len());
}

#[test]
fn layout_width_and_failure_rows_exist_with_their_lowest_indices() {
    let rows = scenarios();

    for (from, to) in LAYOUT_PAIRS {
        for suffix in ["view", "offset", "expanded"] {
            named(&rows, &format!("{from}_{to}_{suffix}"));
        }
        for count in [0, 1, 8, 1023, 1025, 2049] {
            named(&rows, &format!("{from}_{to}_width_{count}"));
        }
    }

    let expect = |name: &str, index: usize| {
        assert_eq!(lowest_index(named(&rows, name)), Some(index), "{name}");
    };
    expect("c128_fail_first", 0);
    expect("c128_fail_tail_1025", 1024);
    expect("c128_fail_tail_2049", 2048);
    expect("c128_fail_block_edge", 1023);
    expect("c128_fail_lowest_of_three", 1500);
    expect("c128_fail_range_tail", 1024);
    expect("c128_fail_i64_tail", 1024);
    expect("c128_fail_i128_tail", 1024);
    expect("c128_fail_u128_tail", 1024);
    expect("c128_fail_u128_negative_tail", 1024);
    expect("c128_fail_bool_imaginary_tail", 1024);
    expect("c128_fail_late_partition", 100_001);

    for clean in ["c128_large_team", "c128_bool_exact_clean"] {
        assert!(matches!(named(&rows, clean).expect, Expect::Value { .. }));
    }

    assert!(named(&rows, "c128_fail_late_partition").invariance);
    assert!(named(&rows, "c128_large_team").invariance);
}

/// The expectations a tiny hand check pins: they are not read back from the oracle.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let rows = scenarios();
    let single = |to: &str, real: f64, imaginary: f64, mode: Mode| -> Scenario {
        scenario(
            format!("hand_{to}"),
            Operand::new(
                "input",
                "c128",
                &[1],
                &[c128_element(real.to_bits(), imaginary.to_bits())],
            ),
            (&C128, numeric_or_half(to), mode),
        )
    };
    let value = |bytes: Vec<u8>| Expect::Value {
        shape: vec![1],
        bytes,
    };
    let refused = |row: Scenario| {
        assert!(matches!(
            row.expect,
            Expect::Error {
                kind: ErrorKind::Execution,
                index: Some(0)
            }
        ));
    };

    // 3.7 + NaN i to I8 in Truncate: the real part cut to 3.
    assert_eq!(
        single("i8", 3.7, f64::NAN, Mode::Truncate).expect,
        value(vec![3])
    );
    // 65280 + infinity i to U16 is exact.
    assert_eq!(
        single("u16", 65280.0, f64::INFINITY, Mode::Exact).expect,
        value(65280u16.to_le_bytes().to_vec())
    );
    // 2^53 + 2, which no F32 holds, is an exact I64.
    assert_eq!(
        single("i64", 9_007_199_254_740_994.0, f64::NAN, Mode::Exact).expect,
        value(9_007_199_254_740_994i64.to_le_bytes().to_vec())
    );
    // 2^127 to U128 is exact and to I128 it saturates; 2^128 and 1e300 saturate U128 and are
    // refused by Exact.
    assert_eq!(
        single("u128", 2f64.powi(127), -0.0, Mode::Exact).expect,
        value((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(
        single("i128", 2f64.powi(127), 0.0, Mode::Saturate).expect,
        value(i128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        single("u128", 2f64.powi(128), 0.0, Mode::Saturate).expect,
        value(u128::MAX.to_le_bytes().to_vec())
    );
    refused(single("u128", 2f64.powi(128), 0.0, Mode::Exact));
    refused(single("u128", 1e300, 0.0, Mode::Exact));
    // Bool: 0 + 0.5i is true under Truncate and refused under Exact; 1 + 0i is true in both.
    assert_eq!(
        single("bool", 0.0, 0.5, Mode::Truncate).expect,
        value(vec![1])
    );
    refused(single("bool", 0.0, 0.5, Mode::Exact));
    assert_eq!(
        single("bool", 1.0, -0.0, Mode::Exact).expect,
        value(vec![1])
    );
    refused(single("bool", 0.0, f64::from_bits(1), Mode::Exact));
    assert!(matches!(
        named(&rows, "c128_i16_exact_reject_above_range").expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(0)
        }
    ));
}

/// Every row equals the library in process (default dispatch): a value's bytes, or an
/// Execution error at the lowest failing index.
#[test]
fn every_c128_row_equals_the_library_in_process() {
    let rows = scenarios();
    assert_eq!(rows.len(), ROW_COUNT);

    for row in &rows {
        let case = seed_case("cast_int", row).unwrap();
        match (run(&case), &row.expect) {
            (Ok(bytes), Expect::Value { bytes: want, .. }) => {
                assert_eq!(&bytes, want, "{}", row.name);
            }
            (Err(error), Expect::Error { kind, index }) => {
                assert_eq!(error.operation_kind(), Some(*kind), "{}", row.name);
                assert_eq!(failing_index(error.message()), *index, "{}", row.name);
            }
            (outcome, expect) => panic!(
                "{}: {:?} where {expect:?}",
                row.name,
                outcome.map(|bytes| bytes.len())
            ),
        }
    }
}

/// The table's size: the pair rows, 112 layout and width rows (seven pairs) and 14 failure rows.
const ROW_COUNT: usize = 291;

fn candidate_binary() -> std::path::PathBuf {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path.push("train-station-candidate");

    path
}

/// Every row through a real candidate worker process.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn every_c128_row_equals_the_candidate_worker() {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(&candidate_binary(), configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    for row in scenarios() {
        let case = seed_case("cast_int", &row).unwrap();

        let request = CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes.clone(), case.fixture.encode().unwrap()),
        );

        let outcome = worker.execute(&request).unwrap();
        match (outcome, &row.expect) {
            (
                WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. },
                Expect::Value { shape, bytes },
            ) => {
                let want: Vec<u64> = shape.iter().map(|dim| *dim as u64).collect();
                assert_eq!(outputs[0].shape(), want, "{}", row.name);
                assert_eq!(outputs[0].bytes(), bytes.as_slice(), "{}", row.name);
            }
            (
                WorkerOutcome::Failure {
                    operation_kind,
                    message,
                    ..
                },
                Expect::Error { kind, index },
            ) => {
                assert_eq!(operation_kind, Some(*kind), "{}", row.name);
                assert_eq!(failing_index(&message), *index, "{}", row.name);
            }
            (outcome, expect) => panic!("{}: {outcome:?} where {expect:?}", row.name),
        }
    }
}
