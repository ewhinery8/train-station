//! Tests of the BF16-source table of `cast_int`: rows and rejection reasons,
//! hand-computed expectations, planted faults, and equality with the library in process and
//! through a candidate worker.

use train_station::ErrorKind;

use super::super::bf16_source::{LAYOUT_PAIRS, bf16_integer, scenarios};
use super::super::cast::{pair_scenarios, pairs, scenario};
use super::super::half_source::targets;
use super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use crate::correctness::dtype_int::tests::{failing_index, run};
use crate::correctness::oracle::int_cast::{Mode, Numeric, Rejection, convert_all, verdict};
use crate::correctness::oracle::int_cast_bf16::BF16;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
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

/// The shipped tables keep their pairs and promotion rows and see BF16 only as rows of the
/// source tables: 154 ordered pairs, 78 promotion rows, the F16 rows (233 + 97) and the BF16
/// rows (269 integer-target and 97 float-target) that follow them.
#[test]
fn the_shipped_tables_carry_the_bfloat16_rows_and_nothing_else_changed() {
    assert!(
        pairs().count() == 154
            && pairs().all(|(from, to)| from.name != "bf16" && to.name != "bf16")
    );

    let promotion = shipped_scenarios("promote_int");
    assert!(promotion.len() == 78 && promotion.iter().all(|row| row.dtype != "bf16"));
    let casts = shipped_scenarios("cast_int");
    let half = casts.iter().filter(|row| row.dtype == "f16").count();
    assert_eq!(half, 233 + 97);
    let bf16 = casts.iter().filter(|row| row.dtype == "bf16").count();
    assert_eq!(bf16, 269 + 97);
    assert_eq!(super::super::half_source::scenarios().len(), 233);
    assert_eq!(scenarios().len(), 269);
}

/// Bit patterns and the values they mean, the value read through the F32 layout that a
/// bfloat16 is the top half of: the vector is not derived from the oracle's decoder.
#[test]
fn the_boundary_vector_holds_the_bfloat16_edges_without_repeats() {
    let vector = super::super::values::boundary("bf16");
    assert!(vector.iter().all(|element| element.len() == 2));
    let distinct: std::collections::HashSet<_> = vector.iter().collect();
    assert_eq!(distinct.len(), vector.len());
    let value = |bits: u16| f32::from_bits(u32::from(bits) << 16);

    for (bits, want) in [
        (0x3F80u16, 1.0f32),
        (0xBF80, -1.0),
        (0x3F00, 0.5),
        (0x4000, 2.0),
        (0x4020, 2.5),
        (0x42FF, 127.5),
        (0x4300, 128.0),
        (0xC300, -128.0),
        (0xC301, -129.0),
        (0x437F, 255.0),
        (0x4380, 256.0),
        (0x46FF, 32640.0),
        (0x4700, 32768.0),
        (0x4780, 65536.0),
        (0x5F00, 9.223_372e18),
        (0x5F80, 1.844_674_4e19),
        (0x7F00, 1.701_411_8e38),
        (0x7F7F, 3.389_531_4e38),
        (0x7F80, f32::INFINITY),
        (0xFF80, f32::NEG_INFINITY),
    ] {
        assert!(vector.contains(&bits.to_le_bytes().to_vec()), "{bits:#06x}");
        assert_eq!(value(bits), want, "{bits:#06x}");
    }

    for bits in [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x7EFF, 0x7F01, 0x7F7E, 0xFF7F, 0x7F81,
        0x7FC0, 0xFFC0, 0xFF81, 0x7FBF, 0xFFFF, 0x7FFF, 0x3F7F, 0x3F81, 0x4301,
    ] {
        assert!(vector.contains(&bits.to_le_bytes().to_vec()), "{bits:#06x}");
    }

    assert_eq!(value(0x0080), f32::MIN_POSITIVE);
    assert_eq!(value(0x0001), 2f32.powi(-126) / 128.0);
    assert!(value(0x7FC0).is_nan() && value(0x7FBF).is_nan());
    assert_eq!(bf16_integer(0), vec![0, 0]);
    assert_eq!(bf16_integer(1), 0x3F80u16.to_le_bytes());
    assert_eq!(bf16_integer(99), 0x42C6u16.to_le_bytes());
    assert_eq!(bf16_integer(255), 0x437Fu16.to_le_bytes());

    for count in 0..256u16 {
        let bits = u16::from_le_bytes(bf16_integer(count).try_into().unwrap());
        assert_eq!(value(bits), f32::from(count), "{count}");
    }
}

/// Every target and mode has its boundary row, every failing one its valid subset and one
/// single-element row per rejection reason: no silent pair drop.
#[test]
fn every_target_and_mode_has_its_rows_and_every_rejection_reason() {
    let rows = scenarios();
    assert_eq!(targets().count(), 11);

    for to in targets() {
        for mode in Mode::ALL {
            let stem = format!("bf16_{}_{}", to.name, mode.name());
            let own = named(&rows, &stem);
            assert_eq!(own.dtype, "bf16");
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
        named(&rows, &format!("bf16_i8_exact_reject_{reason}"));
    }

    for reason in [
        "nan",
        "positive_infinity",
        "negative_infinity",
        "above_range",
        "below_range",
    ] {
        named(&rows, &format!("bf16_u8_truncate_reject_{reason}"));
    }

    // The 128-bit targets reject from both sides and saturate on a value 16-bit floats
    // cannot reach.
    for reason in ["above_range", "below_range"] {
        named(&rows, &format!("bf16_i128_exact_reject_{reason}"));
        named(&rows, &format!("bf16_i128_truncate_reject_{reason}"));
    }
    named(&rows, "bf16_u128_exact_reject_below_range");
    named(&rows, "bf16_u128_truncate_reject_below_range");
    assert!(
        rows.iter()
            .all(|row| row.name != "bf16_u128_exact_reject_above_range"),
        "every positive finite BF16 fits U128"
    );
    named(&rows, "bf16_bool_exact_reject_not_boolean");

    // Saturate holds only the clean rows: every bfloat16 converts, NaN to zero.
    assert!(rows.iter().all(|row| {
        !row.name.starts_with("bf16_i8_saturate") && !row.name.starts_with("bf16_i128_saturate")
            || matches!(row.expect, Expect::Value { .. })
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

    expect("bf16_fail_first", 0);
    expect("bf16_fail_tail_1025", 1024);
    expect("bf16_fail_tail_2049", 2048);
    expect("bf16_fail_block_edge", 1023);
    expect("bf16_fail_lowest_of_three", 1500);
    expect("bf16_fail_range_tail", 1024);
    expect("bf16_fail_i128_tail", 1024);
    expect("bf16_fail_u128_tail", 1024);
    expect("bf16_fail_late_partition", 100_001);

    assert!(matches!(
        named(&rows, "bf16_large_team").expect,
        Expect::Value { .. }
    ));
    assert!(named(&rows, "bf16_fail_late_partition").invariance);
}

/// The expectations a tiny hand check pins: they are not read back from the oracle.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let rows = scenarios();

    let single = |name: &str, bits: u16, mode: Mode| -> Scenario {
        scenario(
            format!("hand_{name}"),
            Operand::new("input", "bf16", &[1], &[bits.to_le_bytes().to_vec()]),
            (&BF16, numeric_or_half(name), mode),
        )
    };

    let value = |bytes: Vec<u8>| Expect::Value {
        shape: vec![1],
        bytes,
    };

    // 0.5 (0x3F00) to I8 in Truncate: zero.
    assert_eq!(single("i8", 0x3F00, Mode::Truncate).expect, value(vec![0]));
    // 65280 (0x477F) to U16 is exact.
    assert_eq!(
        single("u16", 0x477F, Mode::Exact).expect,
        value(65280u16.to_le_bytes().to_vec())
    );
    // 2^127 (0x7F00) is U128's and saturates I128.
    assert_eq!(
        single("u128", 0x7F00, Mode::Exact).expect,
        value((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(
        single("i128", 0x7F00, Mode::Saturate).expect,
        value(i128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        single("i128", 0xFF00, Mode::Exact).expect,
        value(i128::MIN.to_le_bytes().to_vec())
    );
    assert!(matches!(
        named(&rows, "bf16_i16_exact_reject_above_range").expect,
        Expect::Error {
            kind: ErrorKind::Execution,
            index: Some(0)
        }
    ));
}

type Fault = fn(&Numeric, &Numeric, Mode, &[u8]) -> Result<Vec<u8>, Rejection>;

fn is_nan(element: &[u8]) -> bool {
    u16::from_le_bytes([element[0], element[1]]) & 0x7FFF > 0x7F80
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

/// An I128 saturation that stops one short of the greatest value.
#[allow(clippy::too_many_arguments)]
fn wrong_128_bit_bound(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    match verdict(from, to, mode, element) {
        Ok(bytes)
            if mode == Mode::Saturate && to.name == "i128" && bytes == i128::MAX.to_le_bytes() =>
        {
            Ok((i128::MAX - 1).to_le_bytes().to_vec())
        }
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
            pair_scenarios(&BF16, to, mode).iter().any(|row| {
                let mut faulty = Vec::new();
                let mut failure = None;
                for (index, element) in row.operands[0].logical().iter().enumerate() {
                    match fault(&BF16, to, mode, element) {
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
    assert!(table_rejects(wrong_128_bit_bound));
    assert!(table_rejects(truncation_for_the_fraction_refusal));
    assert!(table_rejects(swapped_nan_rule));

    // The oracle is the table's judge: a row is exactly `convert_all` of its elements.
    let rows = scenarios();
    let row = named(&rows, "bf16_i16_saturate");
    let elements = row.operands[0].logical().concat();
    let want = convert_all(&BF16, numeric_or_half("i16"), Mode::Saturate, &elements);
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
fn every_bfloat16_row_equals_the_library_in_process() {
    let rows = scenarios();

    // 163 pair rows, 96 layout and width rows (six pairs) and 10 failure rows.
    assert_eq!(rows.len(), 269);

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
fn every_bfloat16_row_equals_the_candidate_worker() {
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
