//! Tests of the C64-source table of `cast_int`: rows and rejection reasons,
//! hand-computed expectations, planted faults, and equality with the library in process and
//! through a candidate worker.

use train_station::ErrorKind;

use super::super::c64_source::{LAYOUT_PAIRS, c64_element, c64_integer, scenarios};
use super::super::cast::{pairs, scenario};
use super::super::half_source::targets;
use super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use crate::correctness::dtype_int::tests::{failing_index, run};
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c64::C64;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

pub(in super::super) fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("missing row {name}"))
}

fn lowest_index(row: &Scenario) -> Option<usize> {
    match row.expect {
        Expect::Error { index, .. } => index,
        Expect::Value { .. } => None,
    }
}

/// The shipped tables keep their pairs, promotion rows and F16 and BF16 rows, and see C64 only
/// as rows of the source tables: 154 ordered pairs, 78 promotion rows and the 271 + 98 `c64`
/// rows that follow them.
#[test]
fn the_shipped_tables_carry_the_complex_rows_and_nothing_else_changed() {
    assert!(
        pairs().count() == 154 && pairs().all(|(from, to)| from.name != "c64" && to.name != "c64")
    );
    let promotion = shipped_scenarios("promote_int");
    assert!(promotion.len() == 78 && promotion.iter().all(|row| row.dtype != "c64"));
    let casts = shipped_scenarios("cast_int");
    let shipped: Vec<_> = casts
        .iter()
        .filter(|row| row.dtype == "c64")
        .map(|row| &row.name)
        .collect();
    let tables: Vec<_> = scenarios()
        .into_iter()
        .chain(super::super::c64_float::scenarios())
        .map(|row| row.name)
        .collect();

    assert_eq!(shipped.len(), 271 + 98);
    assert!(shipped.into_iter().eq(tables.iter()));
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "f16").count(),
        233 + 97
    );
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "bf16").count(),
        269 + 97
    );
}

/// Bit patterns of each component and the values they mean, read through `f32::from_bits`: the
/// vector is not derived from the oracle's decoder.
#[test]
fn the_boundary_vector_pairs_each_real_edge_with_every_imaginary_part() {
    let vector = super::super::values::boundary("c64");
    assert!(vector.iter().all(|element| element.len() == 8));
    let distinct: std::collections::HashSet<_> = vector.iter().collect();
    assert_eq!(distinct.len(), vector.len());

    let component = |element: &Vec<u8>, part: usize| {
        f32::from_bits(u32::from_le_bytes(
            element[part * 4..part * 4 + 4].try_into().unwrap(),
        ))
    };
    let has = |real: f32, imaginary: f32| {
        vector.iter().any(|element| {
            component(element, 0).to_bits() == real.to_bits()
                && component(element, 1).to_bits() == imaginary.to_bits()
        })
    };

    // Each integer-range edge of the real part against every kind of imaginary part.
    let edges = [
        0.0f32,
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
        2f32.powi(31),
        -(2f32.powi(31)),
        2f32.powi(63),
        2f32.powi(64),
        2f32.powi(127),
        -(2f32.powi(127)),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let imaginary_parts = [
        0.0f32,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::from_bits(1),
    ];

    for real in edges {
        for imaginary in imaginary_parts {
            assert!(has(real, imaginary), "{real} {imaginary}");
        }
    }

    // The pairs Bool reads together: a zero, a one and a fraction beside a nonzero part.
    for (real, imaginary) in [
        (0.0f32, 1.0f32),
        (1.0, 1.0),
        (1.0, 0.0),
        (1.0, -0.0),
        (0.5, 0.0),
        (0.0, 0.5),
        (-1.0, 0.0),
        (2.0, 0.0),
        (f32::NAN, 0.0),
        (0.0, f32::NAN),
        (f32::from_bits(1), 0.0),
        (0.0, f32::from_bits(1)),
        (-0.0, -0.0),
        (f32::INFINITY, f32::NEG_INFINITY),
    ] {
        assert!(has(real, imaginary), "{real} {imaginary}");
    }

    assert_eq!(
        c64_integer(0),
        [0.0f32.to_bits().to_le_bytes(), 0x7FC0_0000u32.to_le_bytes()].concat()
    );
    assert_eq!(
        c64_integer(99)[..4],
        99.0f32.to_le_bytes(),
        "an ordinary element is the integer and a NaN"
    );
    assert!(f32::from_le_bytes(c64_integer(5)[4..].try_into().unwrap()).is_nan());
    assert_eq!(
        c64_element(1, 2),
        [1u32.to_le_bytes(), 2u32.to_le_bytes()].concat()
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
            let stem = format!("c64_{}_{}", to.name, mode.name());
            let own = named(&rows, &stem);
            assert_eq!(own.dtype, "c64");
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
        named(&rows, &format!("c64_i8_exact_reject_{reason}"));
    }

    for reason in [
        "nan",
        "positive_infinity",
        "negative_infinity",
        "above_range",
        "below_range",
    ] {
        named(&rows, &format!("c64_u8_truncate_reject_{reason}"));
    }

    // The 128-bit targets reject from both sides, and U128 only below: no finite F32 reaches
    // 2^128.
    for reason in ["above_range", "below_range"] {
        named(&rows, &format!("c64_i128_exact_reject_{reason}"));
        named(&rows, &format!("c64_i128_truncate_reject_{reason}"));
    }
    named(&rows, "c64_u128_exact_reject_below_range");
    named(&rows, "c64_u128_truncate_reject_below_range");
    assert!(
        rows.iter()
            .all(|row| row.name != "c64_u128_exact_reject_above_range"),
        "every positive finite F32 fits U128"
    );
    named(&rows, "c64_bool_exact_reject_not_boolean");

    // Saturate converts every real part, a NaN to zero, whatever the imaginary part: its rows
    // to the integers are all values.
    assert!(
        rows.iter()
            .filter(|row| row.name.contains("_saturate") && !row.name.starts_with("c64_bool"))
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
    expect("c64_fail_first", 0);
    expect("c64_fail_tail_1025", 1024);
    expect("c64_fail_tail_2049", 2048);
    expect("c64_fail_block_edge", 1023);
    expect("c64_fail_lowest_of_three", 1500);
    expect("c64_fail_range_tail", 1024);
    expect("c64_fail_i128_tail", 1024);
    expect("c64_fail_u128_tail", 1024);
    expect("c64_fail_bool_imaginary_tail", 1024);
    expect("c64_fail_late_partition", 100_001);

    for clean in ["c64_large_team", "c64_bool_exact_clean"] {
        assert!(matches!(named(&rows, clean).expect, Expect::Value { .. }));
    }
    assert!(named(&rows, "c64_fail_late_partition").invariance);
}

/// The expectations a tiny hand check pins: they are not read back from the oracle.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let rows = scenarios();
    let single = |to: &str, real: f32, imaginary: f32, mode: Mode| -> Scenario {
        scenario(
            format!("hand_{to}"),
            Operand::new(
                "input",
                "c64",
                &[1],
                &[c64_element(real.to_bits(), imaginary.to_bits())],
            ),
            (&C64, numeric_or_half(to), mode),
        )
    };
    let value = |bytes: Vec<u8>| Expect::Value {
        shape: vec![1],
        bytes,
    };

    // 3.7 + NaN i to I8 in Truncate: the real part cut to 3.
    assert_eq!(
        single("i8", 3.7, f32::NAN, Mode::Truncate).expect,
        value(vec![3])
    );
    // 65280 + infinity i to U16 is exact.
    assert_eq!(
        single("u16", 65280.0, f32::INFINITY, Mode::Exact).expect,
        value(65280u16.to_le_bytes().to_vec())
    );
    // 2^127 to U128 is exact and to I128 it saturates.
    assert_eq!(
        single("u128", 2f32.powi(127), -0.0, Mode::Exact).expect,
        value((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(
        single("i128", 2f32.powi(127), 0.0, Mode::Saturate).expect,
        value(i128::MAX.to_le_bytes().to_vec())
    );
    // Bool: 0 + 0.5i is true under Truncate and refused under Exact; 1 + 0i is true in both.
    assert_eq!(
        single("bool", 0.0, 0.5, Mode::Truncate).expect,
        value(vec![1])
    );
    assert!(matches!(
        single("bool", 0.0, 0.5, Mode::Exact).expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(0)
        }
    ));
    assert_eq!(
        single("bool", 1.0, -0.0, Mode::Exact).expect,
        value(vec![1])
    );
    assert!(matches!(
        named(&rows, "c64_i16_exact_reject_above_range").expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(0)
        }
    ));
}

/// Every row equals the library in process (default dispatch): a value's bytes, or an
/// Execution error at the lowest failing index.
#[test]
fn every_complex_row_equals_the_library_in_process() {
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

/// The table's size: the pair rows, 96 layout and width rows (six pairs) and 12 failure rows.
const ROW_COUNT: usize = 271;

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
fn every_complex_row_equals_the_candidate_worker() {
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
