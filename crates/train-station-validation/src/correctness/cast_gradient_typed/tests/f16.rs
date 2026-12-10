//! The F16-source table, oracle and judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives, the independent
//! binary16 rounding the table relies on, the executor routing, the planted faults only a half
//! leaf can show (a gradient kept at F32 width, an F32 intermediate step, a dropped real
//! projection) and the proof that the F16 table ships after the unmoved F32 and F64 sets.
use std::collections::BTreeSet;

use train_station::ErrorKind;

use super::super::oracle::{BFLOAT16, BINARY16, HalfLane, cast_back_half, leaf_gradient};
use super::super::scenarios::{DETACHED, scenarios};
use super::super::scenarios_f16::{DIFFERENTIABLE_F16, scenarios_f16};
use super::super::scenarios_f64::scenarios_f64;
use super::super::seeds::{cases, ledger_rows, seed_case};
use super::super::{
    CastGradientScenario, Expected, NativeClass, Seed, Source, SourceDtype, View, named,
};
use crate::correctness::cast_gradient_typed::tests::f64::{
    accepted, gradient_of, run_through_candidate, with_gradient,
};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus, EquivalenceKind};

fn scenario16(stem: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_f16_{stem}"))
        .unwrap_or_else(|| panic!("no F16 scenario {stem}"))
}

#[test]
fn the_f16_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();

    for scenario in scenarios_f16() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert_eq!(scenario.source_dtype(), SourceDtype::F16);
        assert!(scenario.name().starts_with("cast_gradient_typed_f16_"));
        assert!(std::ptr::eq(named(&scenario.name()).unwrap(), scenario));
    }

    let pairs: BTreeSet<(&str, &str)> = scenarios_f16()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();

    // F16 is the source's own dtype: that cast returns the source.
    assert_eq!(DIFFERENTIABLE_F16.len() + DETACHED.len(), 16);
    for target in DIFFERENTIABLE_F16.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(pairs.contains(&(*target, mode.name())), "{target} {mode:?}");
        }
    }

    assert!(!pairs.iter().any(|(target, _)| *target == "f16"));
    assert_eq!(pairs.len(), 16 * 3);

    // Four targets x (3 specials + 6 layouts + 2 empties), the F64 target without its empties
    // (an empty F64 cotangent has no wire dtype), two double-rounding rows, and 11 detached
    // targets x 3 modes x 7 vectors.
    assert_eq!(scenarios_f16().len(), 4 * 11 + 9 + 2 + 11 * 3 * 7);
    assert_eq!(names.len(), scenarios_f16().len());
    assert!(named("cast_gradient_typed_f16_f16_exact_vector").is_none());
    assert!(named("cast_gradient_typed_f16_f64_exact_empty").is_none());
}

#[test]
fn the_f16_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    for target in DIFFERENTIABLE_F16 {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "slice",
            "expanded",
            "transposed",
        ] {
            scenario16(&format!("{target}_exact_{label}"));
        }

        for mode in Mode::ALL {
            scenario16(&format!("{target}_{}_specials", mode.name()));
        }

        if target != "f64" {
            scenario16(&format!("{target}_exact_empty"));
            scenario16(&format!("{target}_exact_empty_matrix"));
        }
    }

    scenario16("f64_exact_double_rounding");
    scenario16("c128_exact_double_rounding");

    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios_f16()
            .iter()
            .filter(|row| row.target() == target)
            .filter_map(|row| match row.expected() {
                Expected::Refused(kind) => Some(*kind),
                Expected::Gradient { .. } => None,
            })
            .collect();

        assert!(classes.contains(&ErrorKind::Gradient), "{target}");
        assert!(classes.contains(&ErrorKind::Execution), "{target}");
    }
}

#[test]
fn the_f16_detached_oracle_classes_are_pinned() {
    let class = |stem: &str| match scenario16(stem).expected() {
        Expected::Refused(kind) => *kind,
        Expected::Gradient { .. } => panic!("{stem} is differentiable"),
    };

    for target in DETACHED {
        assert_eq!(class(&format!("{target}_exact_clean")), ErrorKind::Gradient);
        assert_eq!(
            class(&format!("{target}_exact_fraction")),
            ErrorKind::Execution
        );
    }

    // 65504 fits u16 and the wider integers, not i16, i8 or u8; a half never exceeds 65504.
    assert_eq!(class("u16_exact_large"), ErrorKind::Gradient);
    assert_eq!(class("i16_exact_large"), ErrorKind::Execution);
    assert_eq!(class("i16_saturate_large"), ErrorKind::Gradient);
    assert_eq!(class("i8_exact_large"), ErrorKind::Execution);
    assert_eq!(class("u8_saturate_negative"), ErrorKind::Gradient);
    assert_eq!(class("u8_exact_negative"), ErrorKind::Execution);

    // The smallest subnormal is a fraction: Exact refuses it, Truncate yields zero.
    assert_eq!(class("i32_exact_subnormal"), ErrorKind::Execution);
    assert_eq!(class("i32_truncate_subnormal"), ErrorKind::Gradient);
    assert_eq!(class("bool_exact_subnormal"), ErrorKind::Execution);
    assert_eq!(class("bool_truncate_subnormal"), ErrorKind::Gradient);
    assert_eq!(class("u128_truncate_nan"), ErrorKind::Execution);
    assert_eq!(class("i128_truncate_infinity"), ErrorKind::Execution);
}

/// The rounding is decided against the decoder over every pattern: each finite value is its own
/// pattern, each midpoint of two neighbours ties to the even pattern, and a step either side of
/// it goes to the nearer neighbour.
#[test]
fn the_binary16_rounding_is_decided_at_every_midpoint() {
    for bits in 0..0x7c00u16 {
        let value = f64::from(BINARY16.decode(bits));
        assert_eq!(BINARY16.round(value), bits, "{bits:#06x}");
        assert_eq!(BINARY16.round(-value), bits | 0x8000, "-{bits:#06x}");

        if bits == 0x7bff {
            continue;
        }

        let next = f64::from(BINARY16.decode(bits + 1));
        let middle = (value + next) / 2.0;
        let even = if bits % 2 == 0 { bits } else { bits + 1 };

        assert_eq!(BINARY16.round(middle), even, "{bits:#06x} tie");
        assert_eq!(
            BINARY16.round(middle.next_down()),
            bits,
            "{bits:#06x} below"
        );
        assert_eq!(
            BINARY16.round(middle.next_up()),
            bits + 1,
            "{bits:#06x} above"
        );
    }

    // The midpoint above the largest finite value is the first to overflow (the odd pattern
    // 0x7bff ties to the even infinity pattern).
    assert_eq!(BINARY16.round(65520.0f64.next_down()), 0x7bff);
    assert_eq!(BINARY16.round(65520.0), 0x7c00);
    assert_eq!(BINARY16.round(f64::NEG_INFINITY), 0xfc00);
    assert_eq!(BINARY16.round(1e300), 0x7c00);

    // Zero keeps its sign, a magnitude below half the smallest subnormal rounds to it, and a
    // NaN keeps its sign and is quiet.
    assert_eq!(BINARY16.round(0.0), 0);
    assert_eq!(BINARY16.round(-0.0), 0x8000);
    assert_eq!(BINARY16.round(-1e-300), 0x8000);
    assert_eq!(BINARY16.round(f64::NAN) & 0x7e00, 0x7e00);
    assert_eq!(BINARY16.round(-f64::NAN) & 0xfe00, 0xfe00);
}

#[test]
fn the_f16_oracle_rounds_the_cast_back_once_from_the_exact_cotangent() {
    let tie = 1.0 + 2f64.powi(-11);
    // An F64 value just above a tie rounds up directly; through F32 it becomes the tie and
    // rounds to the even pattern below.
    let wide = tie + 2f64.powi(-40);
    assert_eq!(cast_back_half(&Seed::F64(vec![wide])), [HalfLane(0x3c01)]);
    assert_eq!(wide as f32, tie as f32);
    assert_eq!(BINARY16.round(f64::from(wide as f32)), 0x3c00);
    assert_eq!(
        cast_back_half(&Seed::C128(vec![[wide, f64::NAN]])),
        [HalfLane(0x3c01)]
    );

    // An F32 cotangent, a C64 real part and a bfloat16 pattern round once from their values.
    assert_eq!(
        cast_back_half(&Seed::F32(vec![65520.0, -65520.0, 1.0e-8, tie as f32])),
        [
            HalfLane(0x7c00),
            HalfLane(0xfc00),
            HalfLane(0),
            HalfLane(0x3c00)
        ]
    );
    assert_eq!(
        cast_back_half(&Seed::C64(vec![[2.5, f32::NAN], [f32::INFINITY, 1.0]])),
        [HalfLane(0x4100), HalfLane(0x7c00)]
    );

    // bfloat16 65536 overflows the half range; 2^-25 is half the smallest subnormal and ties to
    // zero; 1.5 * 2^-24 ties to the even subnormal pattern 2.
    let bf16 = |value: f32| BFLOAT16.encode_exact(value);
    assert_eq!(
        cast_back_half(&Seed::Bf16(vec![
            bf16(65536.0),
            bf16(2f32.powi(-25)),
            bf16(1.5 * 2f32.powi(-24)),
            0x7f80,
        ])),
        [HalfLane(0x7c00), HalfLane(0), HalfLane(2), HalfLane(0x7c00)]
    );

    // The leaf scatter adds half lanes as the format does: one rounding of the exact sum.
    let source = Source::f16(&[3, 1], View::Expanded(&[3, 2]), &[0; 3]);
    let lanes = [1.0f64, 2.0, 3.0, 4.0, 5.0, 2049.0].map(|value| HalfLane(BINARY16.round(value)));
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![3, 1]);
    assert_eq!(
        leaf,
        vec![
            HalfLane(0x4200),
            HalfLane(0x4700),
            // 2048 + 5 = 2053 ties between 2052 and 2054 and takes the even pattern 0x6802.
            HalfLane(0x6802)
        ]
    );

    let source = Source::f16(&[3, 2], View::Transposed, &[0; 6]);
    let lanes: Vec<HalfLane> = (1..=6u16).map(|lane| HalfLane(lane << 10)).collect();
    assert_eq!(
        leaf_gradient(&source, &lanes).1,
        [1, 3, 5, 2, 4, 6].map(|lane| HalfLane(lane << 10))
    );
}

#[test]
fn the_f16_wire_names_the_target_and_mode_and_carries_the_cotangent_in_its_own_type() {
    let scenario = scenario16("c128_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 16);

    for (stem, width) in [
        ("f32_exact_vector", 4),
        ("f64_exact_vector", 8),
        ("bf16_exact_vector", 4),
        ("c64_exact_vector", 8),
    ] {
        assert_eq!(
            scenario16(stem).seed_encoded().bytes().len(),
            7 * width,
            "{stem}"
        );
    }

    assert_eq!(
        scenario16("bf16_exact_empty").seed_encoded().bytes().len(),
        0
    );
    assert_eq!(
        scenario16("i8_exact_clean").seed_encoded().bytes().len(),
        3 * 4
    );

    // The leaf is two bytes per element, stored as binary16 (-2.5 is 0xC100).
    let fixture = scenario16("f32_exact_vector").fixture().unwrap();
    assert_eq!(fixture.tensors().len(), 1);
    let encoded = fixture.encode().unwrap();

    assert!(
        encoded
            .windows(2)
            .any(|window| window == 0xc100u16.to_le_bytes())
    );

    // A slice and a transposed leaf import with their declared values and dtype.
    for (stem, shape) in [
        ("f32_exact_slice", vec![4]),
        ("f32_exact_transposed", vec![3, 2]),
    ] {
        let scenario = scenario16(stem);
        let tensors = scenario.fixture().unwrap().import().unwrap();
        assert_eq!(tensors[0].dtype().identity().name, "f16", "{stem}");
        assert_eq!(tensors[0].shape(), shape.as_slice(), "{stem}");
        let want: Vec<f32> = (0..scenario.source().lanes())
            .map(|lane| lane as f32 * 0.5 - 3.0)
            .collect();
        let got = tensors[0].cast(&train_station::F32_DTYPE).unwrap();
        assert_eq!(got.to_vec::<f32>().unwrap(), want, "{stem}");
    }
}

#[test]
fn bad_f16_rows_are_refused() {
    let source =
        |shape: &[usize], view| Source::f16(shape, view, &vec![0u16; shape.iter().product()]);
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };

    assert!(
        make(source(&[3], View::Identity), Seed::F32(vec![0.0; 2])).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::F16(vec![0; 2])).is_err(),
        "an F16 cast of an F16 source is the source"
    );
    let mut nan = source(&[2], View::Offset(1));
    nan.bits = vec![0x7e00; 2];
    assert!(make(nan, Seed::F32(vec![0.0; 2])).is_err(), "a viewed NaN");
    assert!(
        make(source(&[2], View::Offset(1)), Seed::F32(vec![0.0; 2])).is_ok(),
        "a slice of a tracked F16 leaf has a view adjoint"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F64(vec![])).is_err(),
        "an empty F64 cotangent has no wire dtype"
    );
    assert!(
        CastGradientScenario::detached("bad", "f16", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
    assert!(
        CastGradientScenario::detached("bad", "f32", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
}

#[test]
fn the_f16_table_ships_after_the_f32_and_f64_sets_without_moving_them() {
    assert_eq!(scenarios().len(), 252);
    assert_eq!(scenarios_f64().len(), 282);
    assert_eq!(scenarios_f16().len(), 286);

    // The shipped set is the F32, F64, F16, BF16, C64 then C128 table: one case and one ledger row each, the
    // earlier two unmoved at the front, the F16 ones filed at order 1 with dtype f16.
    assert_eq!(cases().len(), 2040);
    assert_eq!(ledger_rows().len(), 2040);
    assert!(ledger_rows()[..534].iter().all(|row| row.dtype() != "f16"));
    assert!(
        cases()[..534]
            .iter()
            .all(|case| !case.scenario.starts_with("cast_gradient_typed_f16_"))
    );

    for ((case, row), scenario) in cases()[534..820]
        .iter()
        .zip(&ledger_rows()[534..820])
        .zip(scenarios_f16())
    {
        assert_eq!(case.scenario, scenario.name());
        assert_eq!(case.family, "cast_int");
        assert_eq!(case.derivative_order, 1);
        assert_eq!(row.dtype(), "f16");
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.checks, row.checks());

        let direct = NativeClass::of(scenario) == NativeClass::Agrees;
        assert_eq!(
            case.equivalence,
            if direct {
                EquivalenceKind::Direct
            } else {
                EquivalenceKind::WorkspaceDivergence
            }
            .as_str()
        );
    }
}

/// The oracle, the judge and the table equal the library on every F16-source scenario.
#[test]
fn every_f16_scenario_matches_the_library() {
    for scenario in scenarios_f16() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_f16_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios_f16().iter().step_by(3) {
        let case = seed_case(scenario);
        let rows = cast_gradient_rows(&case, scenario, (&library(scenario), None));

        // The native row is inconclusive without a reference; the candidate's two pass.
        assert_eq!(
            rows.len(),
            2 + usize::from(NativeClass::of(scenario).has_reference())
        );
        assert!(
            rows.iter()
                .filter(|row| row.kind != CheckKind::Vjp)
                .all(|row| row.status == CheckStatus::Pass),
            "{}",
            scenario.name()
        );
    }

    let scenario = scenario16("bf16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());

    case.fixture = scenario16("bf16_exact_scalar").fixture().unwrap();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}

#[test]
fn an_f16_gradient_with_a_wrong_width_step_or_projection_is_rejected() {
    for stem in [
        "f32_exact_specials",
        "f64_exact_specials",
        "bf16_exact_specials",
        "c64_exact_specials",
        "c128_exact_specials",
        "c128_exact_double_rounding",
        "bf16_exact_expanded",
    ] {
        let scenario = scenario16(stem);
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{stem}");
        let grad = gradient_of(&outcome).clone();

        for lane in 0..grad.bytes().len() / 2 {
            let mut bytes = grad.bytes().to_vec();
            bytes[lane * 2] ^= 1;
            let word = u16::from_le_bytes([grad.bytes()[lane * 2], grad.bytes()[lane * 2 + 1]]);
            let lane_is_nan = word & 0x7fff > 0x7c00;

            // Any NaN equals any NaN: flipping a payload bit of a NaN lane is no fault.
            assert_eq!(
                accepted(scenario, &with_gradient(&outcome, bytes)),
                lane_is_nan,
                "{stem} lane {lane}"
            );
        }

        // The gradient kept at the cast-back dtype's F32 width.
        let widened: Vec<u8> = grad
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|lane| BINARY16.decode(u16::from_le_bytes(*lane)).to_le_bytes())
            .collect();

        assert!(
            !accepted(scenario, &with_gradient(&outcome, widened)),
            "{stem} f32 width"
        );
    }

    // An F32 intermediate step: the wide cotangent narrows to F32, then to F16.
    for stem in ["f64_exact_double_rounding", "c128_exact_double_rounding"] {
        let scenario = scenario16(stem);
        let outcome = library(scenario);

        let double: Vec<u8> = match scenario.seed.as_ref().unwrap() {
            Seed::F64(values) => values.iter().map(|&value| value as f32).collect::<Vec<_>>(),
            Seed::C128(pairs) => pairs.iter().map(|&[real, _]| real as f32).collect(),
            _ => panic!("a wide seed"),
        }
        .iter()
        .flat_map(|&value| BINARY16.round(f64::from(value)).to_le_bytes())
        .collect();

        assert_ne!(double, gradient_of(&outcome).bytes(), "{stem}");
        assert!(
            !accepted(scenario, &with_gradient(&outcome, double)),
            "{stem}"
        );
    }

    // A dropped real projection returns the imaginary component (5.5 is 0x4580 in binary16).
    for stem in ["c64_exact_vector", "c128_exact_vector"] {
        let scenario = scenario16(stem);
        let outcome = library(scenario);
        let lanes = gradient_of(&outcome).bytes().len() / 2;
        let imaginary: Vec<u8> = (0..lanes).flat_map(|_| 0x4580u16.to_le_bytes()).collect();

        assert!(
            !accepted(scenario, &with_gradient(&outcome, imaginary)),
            "{stem}"
        );
    }
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// F16-source scenario.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn f16_cast_gradient_routing_runs_through_the_candidate_worker() {
    run_through_candidate(scenarios_f16());
}
