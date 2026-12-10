use train_station::ErrorKind;

use super::super::cast::pairs;
use super::super::tests::{failing_index, run};
use super::super::{Expect, scenarios as shipped_scenarios, seed_case};
use super::*;
use crate::correctness::oracle::int_cast::{Rejection, convert_all, verdict};
use crate::correctness::oracle::int_cast_f16::HALF;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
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

#[test]
fn the_shipped_tables_carry_the_half_rows_and_nothing_else_changed() {
    assert!(
        pairs().count() == 154 && pairs().all(|(from, to)| from.name != "f16" && to.name != "f16")
    );
    let promotion = shipped_scenarios("promote_int");
    assert!(promotion.len() == 78 && promotion.iter().all(|row| row.dtype != "f16"));
    let shipped: Vec<String> = shipped_scenarios("cast_int")
        .into_iter()
        .filter(|row| row.dtype == "f16")
        .map(|row| row.name)
        .collect();
    let tables: Vec<String> = scenarios()
        .into_iter()
        .chain(super::super::half_float::scenarios())
        .map(|row| row.name)
        .collect();
    assert_eq!(shipped, tables);
}

#[test]
fn the_boundary_vector_holds_the_half_edges_without_repeats() {
    let vector = super::super::values::boundary("f16");
    assert!(vector.iter().all(|element| element.len() == 2));
    let distinct: std::collections::HashSet<_> = vector.iter().collect();
    assert_eq!(distinct.len(), vector.len());

    for bits in [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFE, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00,
        0x7C01, 0x7E00, 0xFE00, 0xFC01, 0x7DFF, 0xFFFF, 0x57FF, 0x5800, 0x5801, 0xD800, 0x5BFF,
        0x5C00, 0x5C01, 0x77FF, 0x7800, 0x7801, 0x3BFF, 0x3C00, 0x3C01,
    ] {
        assert!(vector.contains(&bits.to_le_bytes().to_vec()), "{bits:#06x}");
    }

    assert_eq!(super::half_integer(0), vec![0, 0]);
    assert_eq!(super::half_integer(1), 0x3C00u16.to_le_bytes());
    assert_eq!(super::half_integer(1023), 0x63FEu16.to_le_bytes());
    assert_eq!(super::half_integer(99), 0x5630u16.to_le_bytes());
}

/// Every target and mode has its boundary row, every failing one its valid subset and one
/// single-element row per rejection reason: no silent pair drop.
#[test]
fn every_target_and_mode_has_its_rows_and_every_rejection_reason() {
    let rows = scenarios();
    assert_eq!(targets().count(), 11);
    for to in targets() {
        for mode in Mode::ALL {
            let stem = format!("f16_{}_{}", to.name, mode.name());
            let own = named(&rows, &stem);
            assert_eq!(own.dtype, "f16");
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
        named(&rows, &format!("f16_i8_exact_reject_{reason}"));
    }

    for reason in [
        "nan",
        "positive_infinity",
        "negative_infinity",
        "above_range",
        "below_range",
    ] {
        named(&rows, &format!("f16_u8_truncate_reject_{reason}"));
    }

    named(&rows, "f16_bool_exact_reject_not_boolean");

    // Saturate holds only the clean rows: every half converts, NaN to zero.
    assert!(rows.iter().all(|row| {
        !row.name.starts_with("f16_i8_saturate") || matches!(row.expect, Expect::Value { .. })
    }));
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

    expect("f16_fail_first", 0);
    expect("f16_fail_tail_1025", 1024);
    expect("f16_fail_tail_2049", 2048);
    expect("f16_fail_block_edge", 1023);
    expect("f16_fail_lowest_of_three", 1500);
    expect("f16_fail_range_tail", 1024);
    expect("f16_fail_late_partition", 100_001);

    assert!(matches!(
        named(&rows, "f16_large_team").expect,
        Expect::Value { .. }
    ));
    assert!(named(&rows, "f16_fail_late_partition").invariance);
}

/// The expectations a tiny hand check pins: they are not read back from the oracle.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let rows = scenarios();

    // 0.5 (0x3800) to I8 in Truncate: zero; Exact refuses the fraction.
    let single = |name: &str, bits: u16| -> Scenario {
        let from = &HALF;
        let to = numeric_or_half(name);
        scenario(
            format!("hand_{name}"),
            Operand::new("input", "f16", &[1], &[bits.to_le_bytes().to_vec()]),
            (from, to, Mode::Truncate),
        )
    };

    assert_eq!(
        single("i8", 0x3800).expect,
        Expect::Value {
            shape: vec![1],
            bytes: vec![0]
        }
    );
    assert_eq!(
        single("u16", 0x7BFF).expect,
        Expect::Value {
            shape: vec![1],
            bytes: 65504u16.to_le_bytes().to_vec()
        }
    );
    assert!(matches!(
        named(&rows, "f16_i16_exact_reject_above_range").expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(0)
        }
    ));
}

type Fault = fn(&Numeric, &Numeric, Mode, &[u8]) -> Result<Vec<u8>, Rejection>;

fn is_nan(element: &[u8]) -> bool {
    u16::from_le_bytes([element[0], element[1]]) & 0x7FFF > 0x7C00
}

#[allow(clippy::too_many_arguments)]
fn honest(from: &Numeric, to: &Numeric, mode: Mode, element: &[u8]) -> Result<Vec<u8>, Rejection> {
    verdict(from, to, mode, element)
}

/// An I8 saturation that stops one short of the lower limit.
#[allow(clippy::too_many_arguments)]
fn wrong_saturation_bound(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    match verdict(from, to, mode, element) {
        Ok(bytes) if mode == Mode::Saturate && to.name == "i8" && bytes == [0x80] => Ok(vec![0x81]),
        other => other,
    }
}

/// Exact truncates instead of refusing a fraction.
#[allow(clippy::too_many_arguments)]
fn truncation_for_the_fraction_refusal(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    let mode = if mode == Mode::Exact {
        Mode::Truncate
    } else {
        mode
    };
    verdict(from, to, mode, element)
}

/// The NaN rules of Truncate and Saturate exchanged.
#[allow(clippy::too_many_arguments)]
fn swapped_nan_rule(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    if !is_nan(element) {
        return verdict(from, to, mode, element);
    }
    match mode {
        Mode::Truncate => Ok(vec![0; to.width()]),
        Mode::Saturate => Err(Rejection::NotANumber),
        Mode::Exact => verdict(from, to, mode, element),
    }
}

/// Whether some row of the table differs from what the faulty rule would give.
fn table_rejects(fault: Fault) -> bool {
    targets().any(|to| {
        Mode::ALL.into_iter().any(|mode| {
            pair_scenarios(&HALF, to, mode).iter().any(|row| {
                let mut faulty = Vec::new();
                let mut failure = None;
                for (index, element) in row.operands[0].logical().iter().enumerate() {
                    match fault(&HALF, to, mode, element) {
                        Ok(bytes) => faulty.extend(bytes),
                        Err(_) => {
                            failure = Some(index);
                            break;
                        }
                    }
                }
                let faulty = match failure {
                    Some(index) => Expect::Error {
                        kind: ErrorKind::Execution,
                        index: Some(index),
                    },
                    None => Expect::Value {
                        shape: row.operands[0].view_shape(),
                        bytes: faulty,
                    },
                };
                faulty != row.expect
            })
        })
    })
}

#[test]
fn planted_faults_are_rejected_and_the_control_is_not() {
    assert!(!table_rejects(honest));
    assert!(table_rejects(wrong_saturation_bound));
    assert!(table_rejects(truncation_for_the_fraction_refusal));
    assert!(table_rejects(swapped_nan_rule));

    // The oracle is the table's judge: a row is exactly `convert_all` of its elements.
    let rows = scenarios();
    let row = named(&rows, "f16_i16_saturate");
    let elements = row.operands[0].logical().concat();
    let want = convert_all(&HALF, numeric_or_half("i16"), Mode::Saturate, &elements);

    assert_eq!(
        Ok(match &row.expect {
            Expect::Value { bytes, .. } => bytes.clone(),
            Expect::Error { .. } => panic!("Saturate to I16 holds only clean lanes"),
        }),
        want.map_err(|_: usize| ())
    );
}

/// Every row equals the library in process (default dispatch): a value's bytes, or an
/// Execution error at the lowest failing index.
#[test]
fn every_half_row_equals_the_library_in_process() {
    let rows = scenarios();
    assert_eq!(rows.len(), 233);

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
fn every_half_row_equals_the_candidate_worker() {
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
