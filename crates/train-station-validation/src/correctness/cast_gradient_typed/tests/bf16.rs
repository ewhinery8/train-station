//! The BF16-source table, oracle and judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives, the independent
//! bfloat16 rounding the table relies on, the executor routing, the planted faults only a
//! bfloat16 leaf can show (a gradient kept at F32 width or cut to binary16 width, an F32
//! intermediate step, a dropped real projection) and the proof that the BF16 table ships
//! after the unmoved F32, F64 and F16 sets.
use std::collections::BTreeSet;

use train_station::ErrorKind;

use super::super::oracle::{
    BFLOAT16, BINARY16, Bf16Lane, HalfLane, cast_back_bf16, cast_back_half, leaf_gradient,
};
use super::super::scenarios::{DETACHED, scenarios};
use super::super::scenarios_bf16::{DIFFERENTIABLE_BF16, scenarios_bf16};
use super::super::scenarios_f16::scenarios_f16;
use super::super::scenarios_f64::scenarios_f64;
use super::super::seeds::{cases, ledger_rows, seed_case};
use super::super::{
    CastGradientScenario, Expected, NativeClass, Seed, Source, SourceDtype, View, named,
};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus, EquivalenceKind, ObligationKind};

pub(in super::super) fn scenario_bf16(stem: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_bf16_{stem}"))
        .unwrap_or_else(|| panic!("no BF16 scenario {stem}"))
}

#[test]
fn the_bf16_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();
    for scenario in scenarios_bf16() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert_eq!(scenario.source_dtype(), SourceDtype::Bf16);
        assert!(scenario.name().starts_with("cast_gradient_typed_bf16_"));
        assert!(std::ptr::eq(named(&scenario.name()).unwrap(), scenario));
    }
    let pairs: BTreeSet<(&str, &str)> = scenarios_bf16()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();

    // BF16 is the source's own dtype: that cast returns the source.
    assert_eq!(DIFFERENTIABLE_BF16.len() + DETACHED.len(), 16);
    for target in DIFFERENTIABLE_BF16.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(pairs.contains(&(*target, mode.name())), "{target} {mode:?}");
        }
    }
    assert!(!pairs.iter().any(|(target, _)| *target == "bf16"));
    assert_eq!(pairs.len(), 16 * 3);

    // Four targets x (3 specials + 6 layouts + 2 empties), the F64 target without its empties
    // (an empty F64 cotangent has no wire dtype), two double-rounding rows, and 11 detached
    // targets x 3 modes x 8 vectors.
    assert_eq!(scenarios_bf16().len(), 4 * 11 + 9 + 2 + 11 * 3 * 8);
    assert_eq!(names.len(), scenarios_bf16().len());
    assert!(named("cast_gradient_typed_bf16_bf16_exact_vector").is_none());
    assert!(named("cast_gradient_typed_bf16_f64_exact_empty").is_none());
}

#[test]
fn the_bf16_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    for target in DIFFERENTIABLE_BF16 {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "slice",
            "expanded",
            "transposed",
        ] {
            scenario_bf16(&format!("{target}_exact_{label}"));
        }
        for mode in Mode::ALL {
            scenario_bf16(&format!("{target}_{}_specials", mode.name()));
        }
        if target != "f64" {
            scenario_bf16(&format!("{target}_exact_empty"));
            scenario_bf16(&format!("{target}_exact_empty_matrix"));
        }
    }

    scenario_bf16("f64_exact_double_rounding");
    scenario_bf16("c128_exact_double_rounding");

    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios_bf16()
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
fn the_bf16_detached_oracle_classes_are_pinned() {
    let class = |stem: &str| match scenario_bf16(stem).expected() {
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

    // The largest bfloat16 (about 3.39e38) is an integer below 2^128: it fits u128 only, and
    // 2^127 is the first value past the i128 range; a bfloat16 never exceeds the u128 range.
    assert_eq!(class("u128_exact_large"), ErrorKind::Gradient);
    assert_eq!(class("i128_exact_large"), ErrorKind::Execution);
    assert_eq!(class("i128_saturate_large"), ErrorKind::Gradient);
    assert_eq!(class("u64_exact_large"), ErrorKind::Execution);
    assert_eq!(class("u64_saturate_large"), ErrorKind::Gradient);
    assert_eq!(class("u128_exact_edge127"), ErrorKind::Gradient);
    assert_eq!(class("i128_exact_edge127"), ErrorKind::Execution);
    assert_eq!(class("i128_saturate_edge127"), ErrorKind::Gradient);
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
fn the_bfloat16_rounding_is_decided_at_every_midpoint() {
    for bits in 0..0x7f80u16 {
        let value = f64::from(BFLOAT16.decode(bits));
        assert_eq!(BFLOAT16.round(value), bits, "{bits:#06x}");
        assert_eq!(BFLOAT16.round(-value), bits | 0x8000, "-{bits:#06x}");
        if bits == 0x7f7f {
            continue;
        }
        let next = f64::from(BFLOAT16.decode(bits + 1));
        let middle = (value + next) / 2.0;
        let even = if bits % 2 == 0 { bits } else { bits + 1 };
        assert_eq!(BFLOAT16.round(middle), even, "{bits:#06x} tie");
        assert_eq!(
            BFLOAT16.round(middle.next_down()),
            bits,
            "{bits:#06x} below"
        );
        assert_eq!(
            BFLOAT16.round(middle.next_up()),
            bits + 1,
            "{bits:#06x} above"
        );
    }

    // The midpoint above the largest finite value is the first to overflow (the odd pattern
    // 0x7f7f ties to the even infinity pattern).
    let midpoint = (2.0 - 2f64.powi(-7)) * 2f64.powi(127) + 2f64.powi(119);
    assert_eq!(BFLOAT16.round(midpoint.next_down()), 0x7f7f);
    assert_eq!(BFLOAT16.round(midpoint), 0x7f80);
    assert_eq!(BFLOAT16.round(f64::NEG_INFINITY), 0xff80);
    assert_eq!(BFLOAT16.round(1e300), 0x7f80);
    assert_eq!(BFLOAT16.round(f64::from(f32::MAX)), 0x7f80);

    // Zero keeps its sign, a magnitude below half the smallest subnormal rounds to it, and a
    // NaN keeps its sign and is quiet.
    assert_eq!(BFLOAT16.round(0.0), 0);
    assert_eq!(BFLOAT16.round(-0.0), 0x8000);
    assert_eq!(BFLOAT16.round(-1e-300), 0x8000);
    assert_eq!(BFLOAT16.round(f64::NAN) & 0x7fc0, 0x7fc0);
    assert_eq!(BFLOAT16.round(-f64::NAN) & 0xffc0, 0xffc0);

    // bfloat16 keeps the F32 exponent range: the smallest subnormal is 2^-133.
    assert_eq!(BFLOAT16.decode(1), f32::from_bits(1 << 16));
    assert_eq!(f64::from(BFLOAT16.decode(1)), 2f64.powi(-133));
    assert_eq!(BFLOAT16.decode(0x449a), 1232.0);
}

#[test]
fn the_bf16_oracle_rounds_the_cast_back_once_from_the_exact_cotangent() {
    let tie = 1.0 + 2f64.powi(-8);

    // An F64 value just above a tie rounds up directly; through F32 it becomes the tie and
    // rounds to the even pattern below.
    let wide = tie + 2f64.powi(-40);
    assert_eq!(cast_back_bf16(&Seed::F64(vec![wide])), [Bf16Lane(0x3f81)]);
    assert_eq!(wide as f32, tie as f32);
    assert_eq!(BFLOAT16.round(f64::from(wide as f32)), 0x3f80);
    assert_eq!(
        cast_back_bf16(&Seed::C128(vec![[wide, f64::NAN]])),
        [Bf16Lane(0x3f81)]
    );

    let two_step = BFLOAT16
        .cast_back_through_f32(&Seed::F64(vec![wide]))
        .unwrap();
    assert_eq!(two_step, [0x3f80]);
    assert!(
        BFLOAT16
            .cast_back_through_f32(&Seed::F32(vec![1.0]))
            .is_none()
    );

    // An F32 cotangent and a C64 real part round once from their values: the F32 value at the
    // overflow midpoint ties to the even infinity pattern, one step below it stays finite.
    let midpoint = f32::from_bits(0x7f7f_8000);
    assert_eq!(
        cast_back_bf16(&Seed::F32(vec![
            midpoint,
            f32::from_bits(0x7f7f_7fff),
            -midpoint,
            f32::from_bits(1),
            tie as f32,
            f32::MAX,
        ])),
        [
            Bf16Lane(0x7f80),
            Bf16Lane(0x7f7f),
            Bf16Lane(0xff80),
            Bf16Lane(0),
            Bf16Lane(0x3f80),
            Bf16Lane(0x7f80)
        ]
    );
    assert_eq!(
        cast_back_bf16(&Seed::C64(vec![[2.5, f32::NAN], [f32::INFINITY, 1.0]])),
        [Bf16Lane(0x4020), Bf16Lane(0x7f80)]
    );

    // A binary16 pattern rounds through the bfloat16 cut: 65504 (the largest half) is nearer
    // 65536 than 65280, 1 + 2^-8 ties to the even pattern, the smallest half subnormal is
    // exact, and infinity stays infinity.
    let f16 = |value: f32| BINARY16.encode_exact(value);
    assert_eq!(
        cast_back_bf16(&Seed::F16(vec![
            f16(65504.0),
            f16(1.0 + 2f32.powi(-8)),
            f16(2f32.powi(-24)),
            0x7c00,
        ])),
        [
            Bf16Lane(BFLOAT16.round(65536.0)),
            Bf16Lane(0x3f80),
            Bf16Lane(BFLOAT16.round(2f64.powi(-24))),
            Bf16Lane(0x7f80)
        ]
    );

    // The leaf scatter adds bfloat16 lanes as the format does: one rounding of the exact sum.
    let source = Source::bf16(&[3, 1], View::Expanded(&[3, 2]), &[0; 3]);
    let lanes = [1.0f64, 2.0, 3.0, 4.0, 256.0, 1.0].map(|value| Bf16Lane(BFLOAT16.round(value)));
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![3, 1]);
    assert_eq!(
        leaf,
        vec![
            Bf16Lane(BFLOAT16.round(3.0)),
            Bf16Lane(BFLOAT16.round(7.0)),
            // 256 + 1 = 257 ties between 256 and 258 and takes the even pattern.
            Bf16Lane(BFLOAT16.round(256.0))
        ]
    );
    assert_eq!(BFLOAT16.round(257.0), BFLOAT16.round(256.0));

    let source = Source::bf16(&[3, 2], View::Transposed, &[0; 6]);
    let lanes: Vec<Bf16Lane> = (1..=6u16).map(|lane| Bf16Lane(lane << 7)).collect();
    assert_eq!(
        leaf_gradient(&source, &lanes).1,
        [1, 3, 5, 2, 4, 6].map(|lane| Bf16Lane(lane << 7))
    );

    // The same cotangent cast back to a binary16 leaf would be a different, narrower rounding.
    assert_ne!(
        cast_back_half(&Seed::F64(vec![65520.0])),
        [HalfLane(BFLOAT16.round(65520.0))]
    );
}

#[test]
fn the_bf16_wire_names_the_target_and_mode_and_carries_the_cotangent_in_its_own_type() {
    let scenario = scenario_bf16("c128_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 16);

    for (stem, width) in [
        ("f32_exact_vector", 4),
        ("f64_exact_vector", 8),
        ("f16_exact_vector", 4),
        ("c64_exact_vector", 8),
    ] {
        assert_eq!(
            scenario_bf16(stem).seed_encoded().bytes().len(),
            7 * width,
            "{stem}"
        );
    }
    assert_eq!(
        scenario_bf16("f16_exact_empty")
            .seed_encoded()
            .bytes()
            .len(),
        0
    );
    assert_eq!(
        scenario_bf16("i8_exact_clean").seed_encoded().bytes().len(),
        3 * 4
    );

    // The leaf is two bytes per element, stored as bfloat16 (-2.5 is 0xC020).
    let fixture = scenario_bf16("f32_exact_vector").fixture().unwrap();
    assert_eq!(fixture.tensors().len(), 1);
    let encoded = fixture.encode().unwrap();
    assert!(
        encoded
            .windows(2)
            .any(|window| window == 0xc020u16.to_le_bytes())
    );

    // The slice's skipped leading storage holds the bfloat16 sentinel, not a binary16 one.
    let slice = scenario_bf16("f32_exact_slice")
        .fixture()
        .unwrap()
        .encode()
        .unwrap();
    assert!(
        slice
            .windows(4)
            .any(|window| window == [0x9a, 0x44, 0x9a, 0x44])
    );

    // A slice and a transposed leaf import with their declared values and dtype.
    for (stem, shape) in [
        ("f32_exact_slice", vec![4]),
        ("f32_exact_transposed", vec![3, 2]),
    ] {
        let scenario = scenario_bf16(stem);
        let tensors = scenario.fixture().unwrap().import().unwrap();
        assert_eq!(tensors[0].dtype().identity().name, "bf16", "{stem}");
        assert_eq!(tensors[0].shape(), shape.as_slice(), "{stem}");
        let want: Vec<f32> = (0..scenario.source().lanes())
            .map(|lane| lane as f32 * 0.5 - 3.0)
            .collect();
        let got = tensors[0].cast(&train_station::F32_DTYPE).unwrap();
        assert_eq!(got.to_vec::<f32>().unwrap(), want, "{stem}");
    }
}

#[test]
fn bad_bf16_rows_are_refused() {
    let source =
        |shape: &[usize], view| Source::bf16(shape, view, &vec![0u16; shape.iter().product()]);
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };

    assert!(
        make(source(&[3], View::Identity), Seed::F32(vec![0.0; 2])).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::Bf16(vec![0; 2])).is_err(),
        "a BF16 cast of a BF16 source is the source"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::F16(vec![0; 2])).is_ok(),
        "an F16 cotangent of a BF16 source rounds through BF16"
    );

    let mut nan = source(&[2], View::Offset(1));
    nan.bits = vec![0x7fc0; 2];
    assert!(make(nan, Seed::F32(vec![0.0; 2])).is_err(), "a viewed NaN");
    assert!(
        make(source(&[2], View::Offset(1)), Seed::F32(vec![0.0; 2])).is_ok(),
        "a slice of a tracked BF16 leaf has a view adjoint"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F64(vec![])).is_err(),
        "an empty F64 cotangent has no wire dtype"
    );
    assert!(
        CastGradientScenario::detached("bad", "bf16", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
    assert!(
        CastGradientScenario::detached("bad", "f32", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
}

#[test]
fn the_bf16_table_ships_after_the_f32_f64_and_f16_sets_without_moving_them() {
    assert_eq!(scenarios().len(), 252);
    assert_eq!(scenarios_f64().len(), 282);
    assert_eq!(scenarios_f16().len(), 286);
    assert_eq!(scenarios_bf16().len(), 319);

    // The shipped set is the F32, F64, F16, BF16, C64 then C128 table: one case and one ledger row each,
    // the earlier three unmoved at the front, the BF16 ones filed at order 1 with dtype bf16.
    assert_eq!(cases().len(), 2040);
    assert_eq!(ledger_rows().len(), 2040);
    assert!(ledger_rows()[..820].iter().all(|row| row.dtype() != "bf16"));
    assert!(
        cases()[..820]
            .iter()
            .all(|case| !case.scenario.starts_with("cast_gradient_typed_bf16_"))
    );

    for ((case, row), scenario) in cases()[820..]
        .iter()
        .zip(&ledger_rows()[820..])
        .zip(scenarios_bf16())
    {
        assert_eq!(case.scenario, scenario.name());
        assert_eq!(case.family, "cast_int");
        assert_eq!(case.derivative_order, 1);
        assert_eq!(row.dtype(), "bf16");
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
        assert_eq!(
            row.kind() == ObligationKind::SupportedDomain,
            direct,
            "{}",
            scenario.name()
        );
    }
}

/// The oracle, the judge and the table equal the library on every BF16-source scenario.
#[test]
fn every_bf16_scenario_matches_the_library() {
    for scenario in scenarios_bf16() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_bf16_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios_bf16().iter().step_by(3) {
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

    let scenario = scenario_bf16("f16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());
    case.fixture = scenario_bf16("f16_exact_scalar").fixture().unwrap();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}
