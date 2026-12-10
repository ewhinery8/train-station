//! Tests of the BF16-source float and complex table of `cast_int`: rows, the
//! pair count across both BF16 tables, hand-computed expectations, planted faults, the
//! component-wise NaN comparison, and equality with the library in process and through a
//! candidate worker.

use std::collections::HashSet;

use super::super::bf16_float::{floats, scenario, scenarios, vector};
use super::super::bf16_source;
use super::super::half_source::targets;
use super::super::nan_compare::Floats;
use super::super::{Expect, Operand, Scenario, scenarios as shipped_scenarios, seed_case};
use crate::correctness::dtype_int::tests::run;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_bf16::Bf16Target;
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

/// The rows have unique names, carry the reference and the component-wise NaN rule, and ship.
#[test]
fn the_float_table_has_distinct_rows_that_the_reference_answers() {
    let rows = scenarios();
    assert_eq!(rows.len(), 15 + 80 + 2);
    let distinct: HashSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(distinct.len(), rows.len());
    assert!(rows.iter().all(|row| row.dtype == "bf16" && row.reference));
    assert!(rows.iter().all(|row| row.floats.is_some()));
    assert_eq!(
        rows.iter().filter(|row| row.invariance).count(),
        2,
        "one narrow and one wide element"
    );

    // The rows follow the F16 rows: 233 + 97 of the F16 source and then these 97 float rows.
    let casts = shipped_scenarios("cast_int");
    assert_eq!(
        casts.iter().filter(|row| row.dtype == "f16").count(),
        233 + 97
    );
    let shipped: Vec<_> = casts
        .iter()
        .filter(|row| row.dtype == "bf16")
        .map(|row| &row.name)
        .collect();
    let tables: Vec<_> = bf16_source::scenarios()
        .into_iter()
        .chain(scenarios())
        .map(|row| row.name)
        .collect();

    assert_eq!(shipped.len(), 269 + 97);
    assert!(shipped.into_iter().eq(tables.iter()));
}

/// Every one of the 16 targets has its boundary row in each of the three modes across the
/// integer and float tables: no silent pair drop (48 stems, and the two tables share no row
/// name).
#[test]
fn all_sixteen_targets_and_three_modes_are_present_once() {
    let float_rows = scenarios();
    let integer_rows = bf16_source::scenarios();
    let mut stems = HashSet::new();

    for (target, mode) in Bf16Target::ALL
        .into_iter()
        .flat_map(|target| Mode::ALL.into_iter().map(move |mode| (target, mode)))
    {
        let name = format!("bf16_{}_{}", target.name(), mode.name());
        named(&float_rows, &name);
        assert!(stems.insert(name));
    }

    for target in targets() {
        for mode in Mode::ALL {
            let name = format!("bf16_{}_{}", target.name, mode.name());
            named(&integer_rows, &name);
            assert!(stems.insert(name));
        }
    }

    assert_eq!(stems.len(), 16 * 3);
    assert_eq!(targets().count() + Bf16Target::ALL.len(), 16);

    let integer_names: HashSet<_> = integer_rows.iter().map(|row| &row.name).collect();
    assert!(
        float_rows
            .iter()
            .all(|row| !integer_names.contains(&row.name))
    );

    // The two tables together: 269 integer-target rows and 97 float rows.
    assert_eq!(integer_rows.len() + float_rows.len(), 269 + 97);
    // No mode changes a float target: the three boundary rows of a target are one result.
    for target in Bf16Target::ALL {
        let stem = format!("bf16_{}", target.name());
        let exact = value_bytes(named(&float_rows, &format!("{stem}_exact")));
        for mode in ["truncate", "saturate"] {
            assert_eq!(
                exact,
                value_bytes(named(&float_rows, &format!("{stem}_{mode}")))
            );
        }
    }
}

/// The F16 vector adds the subnormal and overflow edges to the shared bfloat16 vector; every
/// other target uses the shared vector unchanged.
#[test]
fn the_f16_vector_adds_the_edges_and_the_other_targets_do_not() {
    let shared = super::super::values::boundary("bf16");
    for target in [
        Bf16Target::F32,
        Bf16Target::F64,
        Bf16Target::C64,
        Bf16Target::C128,
    ] {
        assert_eq!(vector(target), shared);
    }

    let wide = vector(Bf16Target::F16);
    assert!(wide.len() > shared.len() && wide.starts_with(&shared));
    assert_eq!(wide.iter().collect::<HashSet<_>>().len(), wide.len());
    for edge in [0x3300u16, 0xB3C0, 0x477F, 0x4780, 0xC781, 0x3880, 0x3460] {
        assert!(wide.contains(&bits(edge)), "{edge:#06x}");
    }
}

/// Rows a hand check pins: not read back from `convert`.
#[test]
fn hand_computed_rows_agree_with_the_table() {
    let one = |target: Bf16Target, pattern: u16| {
        value_bytes(&scenario(
            "hand".to_string(),
            Operand::new("input", "bf16", &[1], &[bits(pattern)]),
            target,
            Mode::Truncate,
        ))
        .to_vec()
    };

    assert_eq!(one(Bf16Target::F32, 0xC000), (-2.0f32).to_le_bytes());
    assert_eq!(one(Bf16Target::F64, 0x3F00), 0.5f64.to_le_bytes());
    // 2^16 is past the F16 range (65520 is the halfway above 65504): infinity; 65280 is exact.
    assert_eq!(one(Bf16Target::F16, 0x4780), bits(0x7C00));
    assert_eq!(one(Bf16Target::F16, 0x477F), bits(0x7BF8));
    // 2^-25 is half a quantum (ties to even zero); 1.5 * 2^-24 ties 1 and 2 (even 2).
    assert_eq!(one(Bf16Target::F16, 0x3300), bits(0x0000));
    assert_eq!(one(Bf16Target::F16, 0x33C0), bits(0x0002));
    assert_eq!(one(Bf16Target::F16, 0x3880), bits(0x0400));

    let complex = one(Bf16Target::C64, 0x4040);
    assert_eq!(complex[..4], 3.0f32.to_le_bytes());
    assert_eq!(complex[4..], 0.0f32.to_le_bytes());

    let wide = one(Bf16Target::C128, 0x8000);
    assert_eq!(wide[..8], (-0.0f64).to_le_bytes());
    assert_eq!(wide[8..], 0.0f64.to_le_bytes());
}

type Fault = fn(Bf16Target, &[u8]) -> Vec<u8>;

fn honest(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    target.convert(element)
}

/// The value of a bfloat16 pattern, read as the top half of an F32 (not the oracle's decoder).
fn value(element: &[u8]) -> f64 {
    let word = u32::from(u16::from_le_bytes([element[0], element[1]])) << 16;
    f64::from(f32::from_bits(word))
}

/// A finite value past F16's greatest saturates to 65504 instead of overflowing to infinity.
fn overflow_saturates(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let out = target.convert(element);
    if target == Bf16Target::F16 && out[1] & 0x7F == 0x7C && value(element).is_finite() {
        return bits(u16::from_le_bytes([out[0], out[1]]) & 0x8000 | 0x7BFF);
    }
    out
}

/// The overflow starts one bfloat16 step early: 65280 is already infinity.
fn overflow_one_step_early(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    if target == Bf16Target::F16 && value(element).abs() == 65280.0 {
        return bits(if value(element) < 0.0 { 0xFC00 } else { 0x7C00 });
    }
    target.convert(element)
}

/// A subnormal-grid tie rounds away from zero instead of to even.
fn subnormal_tie_away(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let (x, quantum) = (value(element).abs(), 2f64.powi(-24));
    if target == Bf16Target::F16 && x < 2f64.powi(-14) && (x / quantum).fract() == 0.5 {
        let sign = if value(element).is_sign_negative() {
            0x8000
        } else {
            0
        };
        return bits(((x / quantum) + 0.5) as u16 | sign);
    }
    target.convert(element)
}

/// The subnormal grid truncates instead of rounding to nearest.
fn subnormal_truncation(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let (x, quantum) = (value(element).abs(), 2f64.powi(-24));
    if target == Bf16Target::F16 && x < 2f64.powi(-14) && (x / quantum).fract() != 0.0 {
        let sign = if value(element).is_sign_negative() {
            0x8000
        } else {
            0
        };
        return bits((x / quantum) as u16 | sign);
    }
    target.convert(element)
}

/// A subnormal source widens as zero, and an F16 target flushes below its smallest normal.
fn subnormal_flush(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let source = u16::from_le_bytes([element[0], element[1]]);
    let flushed = |zero: Bf16Target| zero.convert(&(source & 0x8000).to_le_bytes());
    if target == Bf16Target::F32 && source & 0x7F80 == 0 && source & 0x7F != 0 {
        return flushed(target);
    }
    if target == Bf16Target::F16 && value(element) != 0.0 && value(element).abs() < 2f64.powi(-14) {
        return flushed(target);
    }
    target.convert(element)
}

/// A complex element's imaginary part repeats the real part.
fn imaginary_equals_real(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let width = target.component_width();
        let real = out[..width].to_vec();
        out[width..].copy_from_slice(&real);
    }
    out
}

/// The two parts of a complex element exchanged.
fn imaginary_first(target: Bf16Target, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let width = target.component_width();
        let (real, imaginary) = out.split_at_mut(width);
        real.swap_with_slice(imaginary);
    }
    out
}

/// Whether some row differs from what the faulty rule gives (compared bitwise on the NaN-free
/// elements, so a rule that only moves a NaN payload is not what is being tested here).
fn table_rejects(fault: Fault) -> bool {
    let rows = scenarios();
    Bf16Target::ALL.into_iter().any(|target| {
        rows.iter()
            .filter(|row| {
                row.name.starts_with(&format!("bf16_{}_", target.name()))
                    && row.operands[0].view_shape().iter().product::<usize>() > 0
            })
            .any(|row| {
                let faulty: Vec<u8> = row.operands[0]
                    .logical()
                    .iter()
                    .flat_map(|element| fault(target, element))
                    .collect();
                floats(target)
                    .first_disagreement(&faulty, value_bytes(row))
                    .is_some()
            })
    })
}

#[test]
fn planted_faults_are_rejected_and_the_control_is_not() {
    assert!(!table_rejects(honest));
    for fault in [
        overflow_saturates,
        overflow_one_step_early,
        subnormal_tie_away,
        subnormal_truncation,
        subnormal_flush,
        imaginary_equals_real,
        imaginary_first,
    ] {
        assert!(table_rejects(fault));
    }
}

/// The payload-sensitive fault: plain byte equality.
fn bytewise(_: Floats, ours: &[u8], theirs: &[u8]) -> bool {
    ours == theirs
}

/// The component-wise comparison accepts a NaN of another sign or payload and refuses a
/// different number on every target; plain byte equality would refuse the NaN pair, and the
/// planted bytewise rule is therefore the one that disagrees with the contract.
#[test]
fn the_nan_comparison_ignores_payloads_and_a_bytewise_rule_is_rejected() {
    for target in Bf16Target::ALL {
        let spec = floats(target);
        let (quiet, loud) = (
            target.convert(&0x7FC0u16.to_le_bytes()),
            target.convert(&0xFF81u16.to_le_bytes()),
        );
        assert_ne!(quiet, loud);
        assert!(spec.element_agrees(&quiet, &loud), "{}", target.name());
        assert!(!bytewise(spec, &quiet, &loud));

        let (one, two) = (
            target.convert(&0x3F80u16.to_le_bytes()),
            target.convert(&0x4000u16.to_le_bytes()),
        );
        assert!(!spec.element_agrees(&one, &two));
        assert!(!spec.element_agrees(&quiet, &one));
        assert!(
            !spec.element_agrees(
                &target.convert(&0x0000u16.to_le_bytes()),
                &target.convert(&0x8000u16.to_le_bytes())
            ),
            "a signed zero is a different element"
        );
    }

    // A complex NaN real part never excuses a different imaginary part.
    let mut other = Bf16Target::C64.convert(&0xFFC0u16.to_le_bytes());
    other[4..].copy_from_slice(&1.0f32.to_le_bytes());
    let spec = floats(Bf16Target::C64);
    assert!(!spec.element_agrees(&Bf16Target::C64.convert(&0x7FC0u16.to_le_bytes()), &other));
}

/// The row names for the layout, width and large-team rows exist for every target.
#[test]
fn layout_width_and_large_team_rows_exist() {
    let rows = scenarios();

    for target in Bf16Target::ALL {
        let tag = format!("bf16_{}", target.name());
        for suffix in ["view", "offset", "expanded"] {
            named(&rows, &format!("{tag}_{suffix}"));
        }

        for count in [0, 1, 8, 1023, 1025, 2049] {
            let row = named(&rows, &format!("{tag}_width_{count}"));
            assert_eq!(value_bytes(row).len(), count * target.width());
        }
    }

    assert!(named(&rows, "bf16_f16_large_team").invariance);
    assert!(named(&rows, "bf16_c128_large_team").invariance);
    assert_eq!(
        value_bytes(named(&rows, "bf16_c128_large_team")).len(),
        200_000 * 16
    );
}

fn target_of(row: &Scenario) -> Bf16Target {
    Bf16Target::ALL
        .into_iter()
        .find(|target| row.name.starts_with(&format!("bf16_{}_", target.name())))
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

/// All 65,536 bfloat16 patterns convert as the oracle says, for each target and the three
/// modes: a NaN agrees with a NaN of any payload and everything else is bit exact.
#[test]
fn all_bfloat16_patterns_convert_as_the_oracle_says() {
    let all: Vec<Vec<u8>> = (0..=u16::MAX).map(bits).collect();

    for target in Bf16Target::ALL {
        for mode in Mode::ALL {
            let row = scenario(
                format!("bf16_{}_all_{}", target.name(), mode.name()),
                Operand::new("input", "bf16", &[all.len()], &all),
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
