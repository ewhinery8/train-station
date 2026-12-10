//! Tests of the C64-source float and complex table of `cast_int`: rows, the
//! pair count across both C64 tables, hand-computed expectations, and equality with the
//! library in process and through a candidate worker. The planted faults are in `faults`.

pub(super) mod faults;

use std::collections::HashSet;

use super::super::c64_source;
use super::super::half_source::targets;
use super::super::tests::run;
use super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use super::{floats, scenario, scenarios, vector};
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c64::C64Target;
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

fn pair(real: f32, imaginary: f32) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// The rows have unique names, carry the reference and the component-wise NaN rule, and ship.
#[test]
fn the_float_table_has_distinct_shipped_rows_that_the_reference_answers() {
    let rows = scenarios();
    assert_eq!(rows.len(), 15 + 80 + 3);
    let distinct: HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(distinct.len(), rows.len());
    assert!(rows.iter().all(|row| row.dtype == "c64" && row.reference));
    assert!(rows.iter().all(|row| row.floats.is_some()));
    assert_eq!(
        rows.iter().filter(|row| row.invariance).count(),
        3,
        "two narrow and one wide element"
    );

    let casts = shipped_scenarios("cast_int");
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "c64").count(),
        271 + 98
    );
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "f16").count(),
        233 + 97
    );
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "bf16").count(),
        269 + 97
    );

    // The integer table's names do not collide with these.
    let integer_rows = c64_source::scenarios();
    let integer_names: HashSet<_> = integer_rows.iter().map(|row| &row.name).collect();
    assert!(rows.iter().all(|row| !integer_names.contains(&row.name)));
}

/// Every one of the 16 targets has its boundary row in each of the three modes across the
/// integer and float tables: no silent pair drop (48 stems, and the two tables share no row
/// name). Of the 16 pairs, the Bool and ten integer ones are the only ones whose conversion can
/// be undefined, so they are the pairs that needed a native domain check.
#[test]
fn all_sixteen_targets_and_three_modes_are_present_once() {
    let float_rows = scenarios();
    let integer_rows = c64_source::scenarios();
    let mut stems = HashSet::new();

    for (target, mode) in C64Target::ALL
        .into_iter()
        .flat_map(|target| Mode::ALL.into_iter().map(move |mode| (target, mode)))
    {
        let name = format!("c64_{}_{}", target.name(), mode.name());
        named(&float_rows, &name);
        assert!(stems.insert(name));
    }

    for target in targets() {
        for mode in Mode::ALL {
            let name = format!("c64_{}_{}", target.name, mode.name());
            named(&integer_rows, &name);
            assert!(stems.insert(name));
        }
    }

    assert_eq!(stems.len(), 16 * 3);
    assert_eq!(targets().count() + C64Target::ALL.len(), 16);

    // No mode changes a float target: the three boundary rows of a target are one result.
    for target in C64Target::ALL {
        let stem = format!("c64_{}", target.name());
        let exact = value_bytes(named(&float_rows, &format!("{stem}_exact")));
        for mode in ["truncate", "saturate"] {
            assert_eq!(
                exact,
                value_bytes(named(&float_rows, &format!("{stem}_{mode}")))
            );
        }
    }
}

/// The F16 and BF16 vectors add their rounding edges, C128 adds the imaginary boundary, and
/// the three real-valued vectors are the shared one.
#[test]
fn the_vectors_add_the_edges_of_their_target() {
    let (f32_vector, f64_vector) = (vector(C64Target::F32), vector(C64Target::F64));
    assert_eq!(f32_vector, f64_vector);

    for target in [C64Target::F16, C64Target::Bf16, C64Target::C128] {
        let wide = vector(target);
        assert!(wide.len() > f32_vector.len() && wide.starts_with(&f32_vector));
        assert_eq!(wide.iter().collect::<HashSet<_>>().len(), wide.len());
    }

    let has = |target: C64Target, real: u32| {
        vector(target)
            .iter()
            .any(|element| element[..4] == real.to_le_bytes())
    };

    // From the F32 layout: 65520, 2^-25, the subnormal tie 0x387FE000 and the negatives.
    for edge in [
        0x477F_F000u32,
        0xC77F_F000,
        0x3300_0000,
        0xB3C0_0000,
        0x387F_E000,
    ] {
        assert!(has(C64Target::F16, edge), "{edge:#010x}");
    }
    for edge in [0x3F80_8000u32, 0xBF81_8000, 0x7F7F_8000, 0x007F_8000] {
        assert!(has(C64Target::Bf16, edge), "{edge:#010x}");
    }

    // Every NaN pairing of two signs and payloads is in every vector.
    for target in C64Target::ALL {
        let all = vector(target);
        for (real, imaginary) in [
            (0x7F80_0001u32, 0xFFFF_FFFFu32),
            (0xFFC0_0001, 0x7FC0_0000),
            (0x7FC0_0000, 0x7FC0_0000),
        ] {
            let want = [real.to_le_bytes(), imaginary.to_le_bytes()].concat();
            assert!(all.contains(&want), "{}", target.name());
        }
    }

    // C128 puts each F32 boundary value in the imaginary slot beside a one and a NaN.
    let imaginary_subnormal = |real: u32| {
        vector(C64Target::C128)
            .iter()
            .any(|element| element[..4] == real.to_le_bytes() && element[4..] == 1u32.to_le_bytes())
    };
    assert!(imaginary_subnormal(0x3F80_0000) && imaginary_subnormal(0x7FC0_0000));

    // The shared vector pairs every real edge with imaginary parts: a NaN one among them.
    assert!(f32_vector.contains(&pair(1.0, f32::NAN)));
    assert!(f32_vector.contains(&pair(f32::NAN, 1.0)));
}

/// Rows a hand check pins: not read back from `convert`.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let one = |target: C64Target, real: f32, imaginary: f32| {
        value_bytes(&scenario(
            "hand".to_string(),
            Operand::new("input", "c64", &[1], &[pair(real, imaginary)]),
            target,
            Mode::Truncate,
        ))
        .to_vec()
    };

    assert_eq!(one(C64Target::F32, -2.0, f32::NAN), (-2.0f32).to_le_bytes());
    assert_eq!(
        one(C64Target::F64, 0.5, f32::INFINITY),
        0.5f64.to_le_bytes()
    );
    // 65520 is the halfway above the greatest F16 value (infinity); 65504 is exact.
    assert_eq!(one(C64Target::F16, 65520.0, 1.0), 0x7C00u16.to_le_bytes());
    assert_eq!(
        one(C64Target::F16, 65504.0, f32::NAN),
        0x7BFFu16.to_le_bytes()
    );
    // 2^-25 is half a quantum (ties to even zero); 1.5 * 2^-24 ties 1 and 2 (even 2).
    assert_eq!(one(C64Target::F16, 2f32.powi(-25), 0.0), 0u16.to_le_bytes());
    assert_eq!(
        one(C64Target::F16, 1.5 * 2f32.powi(-24), 0.0),
        2u16.to_le_bytes()
    );
    assert_eq!(
        one(C64Target::F16, 2f32.powi(-14), 0.0),
        0x0400u16.to_le_bytes()
    );
    // 1 + 2^-8 is the halfway of 1.0 and 1 + 2^-7 (even 1.0); 1 + 3 * 2^-8 ties up.
    assert_eq!(
        one(C64Target::Bf16, 1.0 + 2f32.powi(-8), 5.0),
        0x3F80u16.to_le_bytes()
    );
    assert_eq!(
        one(C64Target::Bf16, 1.0 + 3.0 * 2f32.powi(-8), 5.0),
        0x3F82u16.to_le_bytes()
    );
    assert_eq!(one(C64Target::Bf16, f32::MAX, 0.0), 0x7F80u16.to_le_bytes());
    let wide = one(C64Target::C128, 3.0, -0.0);
    assert_eq!(wide[..8], 3.0f64.to_le_bytes());
    assert_eq!(wide[8..], (-0.0f64).to_le_bytes());
}

/// The row names for the layout, width and large-team rows exist for every target.
#[test]
fn layout_width_and_large_team_rows_exist() {
    let rows = scenarios();

    for target in C64Target::ALL {
        let tag = format!("c64_{}", target.name());
        for suffix in ["view", "offset", "expanded"] {
            named(&rows, &format!("{tag}_{suffix}"));
        }
        for count in [0, 1, 8, 1023, 1025, 2049] {
            let row = named(&rows, &format!("{tag}_width_{count}"));
            assert_eq!(value_bytes(row).len(), count * target.width());
        }
    }

    for target in ["f16", "bf16", "c128"] {
        assert!(named(&rows, &format!("c64_{target}_large_team")).invariance);
    }

    assert_eq!(
        value_bytes(named(&rows, "c64_c128_large_team")).len(),
        200_000 * 16
    );
}

fn target_of(row: &Scenario) -> C64Target {
    C64Target::ALL
        .into_iter()
        .find(|target| row.name.starts_with(&format!("c64_{}_", target.name())))
        .expect("a float target row")
}

/// Whether the library's bytes agree with a row's, NaN payload aside.
fn agrees(actual: &[u8], row: &Scenario) -> bool {
    floats(target_of(row))
        .first_disagreement(actual, value_bytes(row))
        .is_none()
}

/// Every row equals the library in process (default dispatch) under the component-wise
/// NaN-tolerant comparison.
#[test]
fn every_float_row_equals_the_library_in_process() {
    for row in scenarios() {
        let case = seed_case("cast_int", &row).unwrap();
        let bytes = run(&case).unwrap_or_else(|error| panic!("{}: {error:?}", row.name));
        assert!(agrees(&bytes, &row), "{}", row.name);
    }
}

/// Every F32 pattern whose high half is any of 65,536 values and whose low half is one of seven
/// (the ends, the neighbours of the halfway and a pattern of ones), with a rotating imaginary
/// part, converts as the oracle says for each target and the three modes.
#[test]
fn a_sweep_of_f32_patterns_converts_as_the_oracle_says() {
    let imaginary = [0u32, 0x7FC0_0000, 0xFF80_0000, 0x8000_0000, 0x7F7F_FFFF];
    let mut all = Vec::new();

    for high in 0..=u32::from(u16::MAX) {
        for low in [0u32, 1, 0x1000, 0x7FFF, 0x8000, 0x8001, 0xFFFF] {
            let part = imaginary[all.len() % imaginary.len()];
            all.push([((high << 16) | low).to_le_bytes(), part.to_le_bytes()].concat());
        }
    }

    for target in C64Target::ALL {
        for mode in Mode::ALL {
            let row = scenario(
                format!("c64_{}_sweep_{}", target.name(), mode.name()),
                Operand::new("input", "c64", &[all.len()], &all),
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
                assert!(agrees(outputs[0].bytes(), &row), "{}", row.name);
            }
            outcome => panic!("{}: {outcome:?}", row.name),
        }
    }
}
