//! Tests of the C128-source float and complex table of `cast_int`: rows, the
//! pair count across both C128 tables, hand-computed expectations, and equality with the
//! library in process and through a candidate worker. The planted faults are in `faults`.

pub(super) mod faults;

use std::collections::HashSet;

use super::super::super::half_source::targets;
use super::super::super::tests::run;
use super::super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use super::super::scenarios as integer_scenarios;
use super::{double_rounds, floats, scenario, scenarios, vector};
use crate::correctness::ObligationKind;
use crate::correctness::dtype_int::tests::c64_source_tests::named;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c128::C128Target;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn value_bytes(row: &Scenario) -> &[u8] {
    match &row.expect {
        Expect::Value { bytes, .. } => bytes,
        Expect::Error { .. } => panic!("{}: a float target never fails", row.name),
    }
}

fn pair(real: f64, imaginary: f64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// The rows have unique names, carry the component-wise NaN rule and the reference unless LibTorch
/// double rounds them (pinned below), and ship.
#[test]
fn the_float_table_has_distinct_shipped_rows_that_the_reference_answers() {
    let rows = scenarios();
    assert_eq!(rows.len(), 15 + 80 + 3);
    let distinct: HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(distinct.len(), rows.len());
    assert!(rows.iter().all(|row| row.dtype == "c128"));
    assert!(
        rows.iter()
            .all(|row| row.reference == (row.kind == ObligationKind::SupportedDomain))
    );
    assert!(rows.iter().all(|row| row.floats.is_some()));
    assert_eq!(
        rows.iter().filter(|row| row.invariance).count(),
        3,
        "two narrow and one wide element"
    );

    let casts = shipped_scenarios("cast_int");
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "c128").count(),
        291 + 98
    );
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
    let integer_rows = integer_scenarios();
    let integer_names: HashSet<_> = integer_rows.iter().map(|row| &row.name).collect();
    assert!(rows.iter().all(|row| !integer_names.contains(&row.name)));
}

/// Every one of the 16 targets has its boundary row in each of the three modes across the
/// integer and float tables: no silent pair drop (48 stems, and the two tables share no row
/// name). Of the 16 pairs, the Bool and ten integer ones are the only ones whose conversion can
/// be undefined, so they are the pairs that needed a native domain check; the five
/// float and complex pairs are total for every mode and every value.
#[test]
fn all_sixteen_targets_and_three_modes_are_present_once() {
    let float_rows = scenarios();
    let integer_rows = integer_scenarios();
    let mut stems = HashSet::new();

    for (target, mode) in C128Target::ALL
        .into_iter()
        .flat_map(|target| Mode::ALL.into_iter().map(move |mode| (target, mode)))
    {
        let name = format!("c128_{}_{}", target.name(), mode.name());
        named(&float_rows, &name);
        assert!(stems.insert(name));
    }

    for target in targets() {
        for mode in Mode::ALL {
            let name = format!("c128_{}_{}", target.name, mode.name());
            named(&integer_rows, &name);
            assert!(stems.insert(name));
        }
    }

    assert_eq!(stems.len(), 16 * 3);
    assert_eq!(targets().count() + C128Target::ALL.len(), 16);

    // No mode changes a float target: the three boundary rows of a target are one result.
    for target in C128Target::ALL {
        let stem = format!("c128_{}", target.name());
        let exact = value_bytes(named(&float_rows, &format!("{stem}_exact")));
        for mode in ["truncate", "saturate"] {
            assert_eq!(
                exact,
                value_bytes(named(&float_rows, &format!("{stem}_{mode}")))
            );
        }
    }
}

/// The F32, F16, BF16 and C64 vectors add their rounding edges (each with its negative and the
/// F64 step either side), C64 adds the imaginary boundary, F64 is the shared vector.
#[test]
fn the_vectors_add_the_edges_of_their_target() {
    let f64_vector = vector(C128Target::F64);

    for target in [
        C128Target::F32,
        C128Target::F16,
        C128Target::Bf16,
        C128Target::C64,
    ] {
        let wide = vector(target);
        assert!(wide.len() > f64_vector.len() && wide.starts_with(&f64_vector));
        assert_eq!(wide.iter().collect::<HashSet<_>>().len(), wide.len());
    }

    let has_real = |target: C128Target, real: u64| {
        vector(target)
            .iter()
            .any(|element| element[..8] == real.to_le_bytes())
    };

    // Written as bit patterns: the F32 overflow midpoint 2^128 - 2^103 and a step either side,
    // the F16 tie 65520, the F16 and BF16 ties above one and their negatives.
    let midpoint = 0x47EF_FFFF_F000_0000u64;
    for real in [midpoint - 1, midpoint, midpoint + 1, midpoint | (1 << 63)] {
        assert!(has_real(C128Target::F32, real), "{real:#018x}");
    }
    for real in [
        0x40EF_FE00_0000_0000u64,
        0x40EF_FE00_0000_0001,
        0xC0EF_FE00_0000_0000,
        0x3FF0_0200_0000_0000,
        0x3FF0_0200_0000_0001,
        0x3E70_0000_0000_0000,
    ] {
        assert!(has_real(C128Target::F16, real), "{real:#018x}");
    }
    for real in [
        0x3FF0_1000_0000_0000u64,
        0x3FF0_1000_0000_0001,
        0xBFF0_3000_0000_0000,
        0x47EF_F000_0000_0000,
    ] {
        assert!(has_real(C128Target::Bf16, real), "{real:#018x}");
    }

    // Every NaN pairing of two signs and payloads is in every vector.
    for target in C128Target::ALL {
        let all = vector(target);
        for (real, imaginary) in [
            (0x7FF0_0000_0000_0001u64, 0xFFFF_FFFF_FFFF_FFFFu64),
            (0xFFF8_0000_0000_0001, 0x7FF8_0000_0000_0000),
            (0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000),
        ] {
            let want = [real.to_le_bytes(), imaginary.to_le_bytes()].concat();
            assert!(all.contains(&want), "{}", target.name());
        }
    }

    // C64 puts an F32 edge and each F64 boundary value in the imaginary slot beside a one and
    // a NaN.
    let has_imaginary = |real: u64, imaginary: u64| {
        vector(C128Target::C64).iter().any(|element| {
            element[..8] == real.to_le_bytes() && element[8..] == imaginary.to_le_bytes()
        })
    };

    assert!(has_imaginary(1.0f64.to_bits(), midpoint));
    assert!(has_imaginary(0x7FF8_0000_0000_0000, midpoint));
    assert!(has_imaginary(1.0f64.to_bits(), 1e300f64.to_bits()));
    assert!(has_imaginary(
        1.0f64.to_bits(),
        9_223_372_036_854_775_808.0f64.to_bits()
    ));

    // The shared vector pairs real edges only an F64 holds with imaginary parts.
    assert!(f64_vector.contains(&pair(1e300, f64::NAN)));
    assert!(f64_vector.contains(&pair(9_007_199_254_740_994.0, 0.0)));
    assert!(f64_vector.contains(&pair(f64::NAN, 1.0)));
}

/// Rows a hand check pins: not read back from `convert`.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let one = |target: C128Target, real: f64, imaginary: f64| {
        value_bytes(&scenario(
            "hand".to_string(),
            Operand::new("input", "c128", &[1], &[pair(real, imaginary)]),
            target,
            Mode::Truncate,
        ))
        .to_vec()
    };

    assert_eq!(
        one(C128Target::F32, -2.0, f64::NAN),
        (-2.0f32).to_le_bytes()
    );
    assert_eq!(
        one(C128Target::F64, 0.1, f64::INFINITY),
        0.1f64.to_le_bytes()
    );
    // 0.1 as an F64 is not an F32: the F32 is the nearest one, 0x3DCCCCCD.
    assert_eq!(one(C128Target::F32, 0.1, 0.0), 0x3DCC_CCCDu32.to_le_bytes());
    // 1e300 overflows every narrower float; the sign is kept.
    assert_eq!(
        one(C128Target::F32, 1e300, 0.0),
        f32::INFINITY.to_le_bytes()
    );
    assert_eq!(one(C128Target::F16, -1e300, 0.0), 0xFC00u16.to_le_bytes());
    assert_eq!(one(C128Target::Bf16, 1e300, 0.0), 0x7F80u16.to_le_bytes());
    // 65520 is the halfway above the greatest F16 value (infinity); 65504 is exact.
    assert_eq!(one(C128Target::F16, 65520.0, 1.0), 0x7C00u16.to_le_bytes());
    assert_eq!(
        one(C128Target::F16, 65504.0, f64::NAN),
        0x7BFFu16.to_le_bytes()
    );
    // 2^-25 is half a quantum (ties to even zero); 1.5 * 2^-24 ties 1 and 2 (even 2).
    assert_eq!(
        one(C128Target::F16, 2f64.powi(-25), 0.0),
        0u16.to_le_bytes()
    );
    assert_eq!(
        one(C128Target::F16, 1.5 * 2f64.powi(-24), 0.0),
        2u16.to_le_bytes()
    );
    assert_eq!(
        one(C128Target::F16, 2f64.powi(-14), 0.0),
        0x0400u16.to_le_bytes()
    );
    // 1 + 2^-11 is the halfway of 1.0 and 1 + 2^-10 (even 1.0); a value a hair above it, that an
    // F32 holds as the halfway itself, rounds up from F64.
    let above_tie = f64::from_bits((1.0 + 2f64.powi(-11)).to_bits() + 1);
    assert_eq!(
        one(C128Target::F16, 1.0 + 2f64.powi(-11), 5.0),
        0x3C00u16.to_le_bytes()
    );
    assert_eq!(
        one(C128Target::F16, above_tie, 5.0),
        0x3C01u16.to_le_bytes()
    );
    assert_eq!(
        one(C128Target::Bf16, 1.0 + 2f64.powi(-8), 5.0),
        0x3F80u16.to_le_bytes()
    );
    assert_eq!(
        one(C128Target::Bf16, 1.0 + 3.0 * 2f64.powi(-8), 5.0),
        0x3F82u16.to_le_bytes()
    );
    let wide = one(C128Target::C64, 3.0, -0.0);
    assert_eq!(wide[..4], 3.0f32.to_le_bytes());
    assert_eq!(wide[4..], (-0.0f32).to_le_bytes());
    let split = one(C128Target::C64, 1e300, -1e300);
    assert_eq!(split[..4], f32::INFINITY.to_le_bytes());
    assert_eq!(split[4..], f32::NEG_INFINITY.to_le_bytes());
}

/// The row names for the layout, width and large-team rows exist for every target.
#[test]
fn layout_width_and_large_team_rows_exist() {
    let rows = scenarios();

    for target in C128Target::ALL {
        let tag = format!("c128_{}", target.name());
        for suffix in ["view", "offset", "expanded"] {
            named(&rows, &format!("{tag}_{suffix}"));
        }
        for count in [0, 1, 8, 1023, 1025, 2049] {
            let row = named(&rows, &format!("{tag}_width_{count}"));
            assert_eq!(value_bytes(row).len(), count * target.width());
        }
    }

    for target in ["f16", "bf16", "c64"] {
        assert!(named(&rows, &format!("c128_{target}_large_team")).invariance);
    }

    assert_eq!(
        value_bytes(named(&rows, "c128_c64_large_team")).len(),
        200_000 * 8
    );
}

fn target_of(row: &Scenario) -> C128Target {
    C128Target::ALL
        .into_iter()
        .find(|target| row.name.starts_with(&format!("c128_{}_", target.name())))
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

/// Every F64 pattern whose high 16 bits are any of 65,536 values and whose low 48 bits are one of
/// seven (the ends, the neighbours of a halfway and a pattern of ones), with a rotating
/// imaginary part, converts as the oracle says for each target and the three modes.
#[test]
fn a_sweep_of_f64_patterns_converts_as_the_oracle_says() {
    let imaginary = [
        0u64,
        0x7FF8_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x7FEF_FFFF_FFFF_FFFF,
    ];
    let mut all = Vec::new();

    for high in 0..=u64::from(u16::MAX) {
        for low in [
            0u64,
            1,
            0x0000_1000_0000,
            0x0000_7FFF_FFFF,
            0x0000_8000_0000,
            0x0000_8000_0001,
            0xFFFF_FFFF_FFFF,
        ] {
            let part = imaginary[all.len() % imaginary.len()];
            all.push(pair_bits((high << 48) | low, part));
        }
    }

    for target in C128Target::ALL {
        for mode in Mode::ALL {
            let row = scenario(
                format!("c128_{}_sweep_{}", target.name(), mode.name()),
                Operand::new("input", "c128", &[all.len()], &all),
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

fn pair_bits(real: u64, imaginary: u64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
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

/// LibTorch narrows a C128 to F16 and BF16 through F32, so the 16 rows whose
/// vector holds an F64 value that the F32 step moves (a value just under the F16 overflow
/// midpoint, or one step off a subnormal or normal tie) are independent-only workspace
/// divergences and every other row keeps its reference: the boundary row of each mode, the four
/// widest width rows and the large-team row of F16 and BF16. The F32, F64 and C64 rows never
/// double round.
#[test]
fn the_rows_libtorch_double_rounds_are_the_only_ones_without_a_reference() {
    let rows = scenarios();
    let without: HashSet<_> = rows
        .iter()
        .filter(|row| !row.reference)
        .map(|row| row.name.as_str())
        .collect();

    let mut expected = HashSet::new();
    for tag in ["f16", "bf16"] {
        for suffix in [
            "exact",
            "truncate",
            "saturate",
            "width_1023",
            "width_1024",
            "width_1025",
            "width_2049",
            "large_team",
        ] {
            expected.insert(format!("c128_{tag}_{suffix}"));
        }
    }

    assert_eq!(without.len(), 16);
    assert!(expected.iter().all(|name| without.contains(name.as_str())));
    assert!(
        rows.iter()
            .filter(|row| !row.reference)
            .all(|row| row.kind == ObligationKind::WorkspaceDivergence)
    );

    // The detector: 65520 - 2^-37 is below the F16 overflow midpoint (single rounding gives the
    // greatest finite value) but F32 holds it as 65520 exactly (a tie to infinity).
    let below = pair(f64::from_bits(65520f64.to_bits() - 1), 0.0);
    let ordinary = pair(1.5, 0.0);
    let one = |target, element: &[u8]| {
        double_rounds(
            target,
            &Operand::new("input", "c128", &[1], &[element.to_vec()]),
        )
    };
    assert!(one(C128Target::F16, &below));
    assert!(!one(C128Target::F16, &ordinary));
    assert!(!one(C128Target::F32, &below), "F32 is one rounding");
    assert!(!one(C128Target::F64, &below));
    assert!(!one(C128Target::C64, &below));
}
