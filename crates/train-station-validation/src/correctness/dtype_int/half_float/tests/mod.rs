use std::collections::HashSet;

use super::super::half_source;
use super::super::seed_case;
use super::super::tests::run;
use super::*;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("missing row {name}"))
}

fn value_bytes(row: &Scenario) -> &[u8] {
    match &row.expect {
        Expect::Value { bytes, .. } => bytes,
        Expect::Error { .. } => panic!("{}: a float target never fails", row.name),
    }
}

fn bits(pattern: u16) -> Vec<u8> {
    pattern.to_le_bytes().to_vec()
}

/// The rows have unique names and carry the reference and the invariance flags.
#[test]
fn the_float_table_has_distinct_rows_that_the_reference_answers() {
    let rows = scenarios();
    assert_eq!(rows.len(), 15 + 80 + 2);
    let distinct: HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(distinct.len(), rows.len());
    assert!(rows.iter().all(|row| row.dtype == "f16" && row.reference));
    assert!(rows.iter().all(|row| row.floats.is_some()));
    assert_eq!(
        rows.iter().filter(|row| row.invariance).count(),
        2,
        "one narrow and one wide element"
    );
}

/// Every one of the 16 targets has its boundary row in each of the three modes across the
/// integer and float tables: no silent pair drop.
#[test]
fn all_sixteen_targets_and_three_modes_are_present_once() {
    let float_rows = scenarios();
    let integer_rows = half_source::scenarios();
    let mut stems = HashSet::new();

    for (target, mode) in HalfTarget::ALL
        .into_iter()
        .flat_map(|target| Mode::ALL.into_iter().map(move |mode| (target, mode)))
    {
        let name = format!("f16_{}_{}", target.name(), mode.name());
        named(&float_rows, &name);
        assert!(stems.insert(name));
    }

    for target in half_source::targets() {
        for mode in Mode::ALL {
            let name = format!("f16_{}_{}", target.name, mode.name());
            named(&integer_rows, &name);
            assert!(stems.insert(name));
        }
    }

    assert_eq!(stems.len(), 16 * 3);

    // The two tables never share a row name.
    let integer_names: HashSet<_> = integer_rows.iter().map(|row| &row.name).collect();
    assert!(
        float_rows
            .iter()
            .all(|row| !integer_names.contains(&row.name))
    );

    // No mode changes a float target: the three boundary rows of a target are one result.
    for target in HalfTarget::ALL {
        let stem = format!("f16_{}", target.name());
        let exact = value_bytes(named(&float_rows, &format!("{stem}_exact")));
        for mode in ["truncate", "saturate"] {
            assert_eq!(
                exact,
                value_bytes(named(&float_rows, &format!("{stem}_{mode}")))
            );
        }
    }
}

/// Rows a hand check pins: not read back from `convert`.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let one = |target: HalfTarget, pattern: u16| {
        value_bytes(&scenario(
            "hand".to_string(),
            Operand::new("input", "f16", &[1], &[bits(pattern)]),
            target,
            Mode::Truncate,
        ))
        .to_vec()
    };

    assert_eq!(one(HalfTarget::F32, 0xC000), (-2.0f32).to_le_bytes());
    assert_eq!(one(HalfTarget::F64, 0x3800), 0.5f64.to_le_bytes());
    // The tie 1 + 4/1024 rounds to the even 1.0; 1 + 12/1024 to the even 1 + 2^-6.
    assert_eq!(one(HalfTarget::Bf16, 0x3C04), bits(0x3F80));
    assert_eq!(one(HalfTarget::Bf16, 0x3C0C), bits(0x3F82));

    let complex = one(HalfTarget::C64, 0x4200);
    assert_eq!(complex[..4], 3.0f32.to_le_bytes());
    assert_eq!(complex[4..], 0.0f32.to_le_bytes());

    let wide = one(HalfTarget::C128, 0x8000);
    assert_eq!(wide[..8], (-0.0f64).to_le_bytes());
    assert_eq!(wide[8..], 0.0f64.to_le_bytes());
}

type Fault = fn(HalfTarget, &[u8]) -> Vec<u8>;

fn honest(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    target.convert(element)
}

/// bfloat16 truncates the half's fraction instead of rounding to nearest even.
fn bfloat16_truncation(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target == HalfTarget::Bf16 {
        let half = u16::from_le_bytes([element[0], element[1]]);
        let rounded = u16::from_le_bytes([out[0], out[1]]);
        let finite = half & 0x7C00 != 0x7C00 && half & 0x7FFF != 0;
        if finite && rounded & 0x7F != 0 && half & 0x07 >= 4 {
            out.copy_from_slice(&rounded.saturating_sub(1).to_le_bytes());
        }
    }

    out
}

/// bfloat16 rounds halfway cases up instead of to even.
fn halfway_rounds_up(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    let half = u16::from_le_bytes([element[0], element[1]]);
    let mut out = target.convert(element);
    let finite_normal = half & 0x7C00 != 0x7C00 && half & 0x7C00 != 0;
    if target == HalfTarget::Bf16 && finite_normal && half & 0x07 == 4 {
        let value = u16::from_le_bytes([out[0], out[1]]);
        if value & 1 == 0 {
            out.copy_from_slice(&(value + 1).to_le_bytes());
        }
    }

    out
}

/// A complex element's imaginary part repeats the real part.
fn imaginary_equals_real(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let width = target.component_width();
        let real = out[..width].to_vec();
        out[width..].copy_from_slice(&real);
    }

    out
}

/// The two parts of a complex element exchanged.
fn imaginary_first(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let width = target.component_width();
        let (real, imaginary) = out.split_at_mut(width);
        real.swap_with_slice(imaginary);
    }

    out
}

/// A subnormal half widened as zero (a flush of the narrow format).
fn subnormal_flush(target: HalfTarget, element: &[u8]) -> Vec<u8> {
    let half = u16::from_le_bytes([element[0], element[1]]);
    if half & 0x7C00 == 0 && half & 0x03FF != 0 {
        return target.convert(&(half & 0x8000).to_le_bytes());
    }
    target.convert(element)
}

/// Whether some row differs from what the faulty rule gives (compared bitwise, so a rule
/// that only moves a NaN payload is not what is being tested here).
fn table_rejects(fault: Fault) -> bool {
    let rows = scenarios();
    HalfTarget::ALL.into_iter().any(|target| {
        rows.iter()
            .filter(|row| {
                row.name.starts_with(&format!("f16_{}_", target.name()))
                    && row.operands[0].view_shape().iter().product::<usize>() > 0
            })
            .any(|row| {
                let faulty: Vec<u8> = row.operands[0]
                    .logical()
                    .iter()
                    .flat_map(|element| fault(target, element))
                    .collect();
                !floats(target)
                    .first_disagreement(&faulty, value_bytes(row))
                    .is_none()
            })
    })
}

#[test]
fn planted_faults_are_rejected_and_the_control_is_not() {
    assert!(!table_rejects(honest));

    for fault in [
        bfloat16_truncation,
        halfway_rounds_up,
        imaginary_equals_real,
        imaginary_first,
        subnormal_flush,
    ] {
        assert!(table_rejects(fault));
    }
}

/// The row names, for the layout, width and large-team rows, exist for every target.
#[test]
fn layout_width_and_large_team_rows_exist() {
    let rows = scenarios();
    for target in HalfTarget::ALL {
        let tag = format!("f16_{}", target.name());
        for suffix in ["view", "offset", "expanded"] {
            named(&rows, &format!("{tag}_{suffix}"));
        }
        for count in [0, 1, 8, 1023, 1025, 2049] {
            let row = named(&rows, &format!("{tag}_width_{count}"));
            assert_eq!(value_bytes(row).len(), count * target.width());
        }
    }

    assert!(named(&rows, "f16_bf16_large_team").invariance);
    assert!(named(&rows, "f16_c128_large_team").invariance);
    assert_eq!(
        value_bytes(named(&rows, "f16_c128_large_team")).len(),
        200_000 * 16
    );
}

/// Whether the library's bytes agree with a row's, NaN payload aside.
fn agrees(target: HalfTarget, actual: &[u8], row: &Scenario) -> bool {
    floats(target)
        .first_disagreement(actual, value_bytes(row))
        .is_none()
}

fn target_of(row: &Scenario) -> HalfTarget {
    HalfTarget::ALL
        .into_iter()
        .find(|target| row.name.starts_with(&format!("f16_{}_", target.name())))
        .expect("a float target row")
}

/// Every row equals the library in process (default dispatch) under the NaN-tolerant
/// component-wise comparison.
#[test]
fn every_float_row_equals_the_library_in_process() {
    for row in scenarios() {
        let case = seed_case("cast_int", &row).unwrap();
        let bytes = run(&case).unwrap_or_else(|error| panic!("{}: {error:?}", row.name));
        assert!(agrees(target_of(&row), &bytes, &row), "{}", row.name);
    }
}

/// All 65,536 half patterns convert as the oracle says, for each target and the three
/// modes: a NaN agrees with a NaN of any payload and everything else is bit exact.
#[test]
fn all_half_patterns_convert_as_the_oracle_says() {
    let all: Vec<Vec<u8>> = (0..=u16::MAX).map(bits).collect();

    for target in HalfTarget::ALL {
        for mode in Mode::ALL {
            let row = scenario(
                format!("f16_{}_all_{}", target.name(), mode.name()),
                Operand::new("input", "f16", &[all.len()], &all),
                target,
                mode,
            );

            let case = seed_case("cast_int", &row).unwrap();
            let bytes = run(&case).unwrap();
            assert_eq!(
                floats(target).first_disagreement(&bytes, value_bytes(&row)),
                None,
                "{}",
                row.name
            );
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
fn every_float_row_equals_the_candidate_worker() {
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

        match worker.execute(&request).unwrap() {
            WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. } => {
                let Expect::Value { shape, .. } = &row.expect else {
                    panic!("{}", row.name);
                };

                let want: Vec<u64> = shape.iter().map(|dim| *dim as u64).collect();
                assert_eq!(outputs[0].shape(), want, "{}", row.name);
                assert!(
                    agrees(target_of(&row), outputs[0].bytes(), &row),
                    "{}",
                    row.name
                );
            }
            outcome => panic!("{}: {outcome:?}", row.name),
        }
    }
}
