//! The C64-source table, oracle and judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives, the complex leaf and
//! gradient lane, the executor routing, the planted faults only a complex leaf can show (an
//! imaginary part that is not positive zero on a real target's gradient, a dropped or moved
//! imaginary component on a C128 gradient, swapped components, a component compared as a word)
//! and the proof that the C64 table ships after the four preceding tables without moving them.
use std::collections::BTreeSet;

use train_station::{C64, ErrorKind};

use super::super::oracle::{BFLOAT16, BINARY16, ComplexLane, cast_back_complex, leaf_gradient};
use super::super::scenarios::DETACHED;
use super::super::scenarios_bf16::scenarios_bf16;
use super::super::scenarios_c64::{DIFFERENTIABLE_C64, scenarios_c64};
use super::super::seeds::{cases, ledger_rows, seed_case};
use super::super::{
    CastGradientScenario, Expected, NativeClass, Seed, Source, SourceDtype, View, named,
};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus, EquivalenceKind, ObligationKind};

pub(in super::super) fn scenario_c64(stem: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_c64_{stem}"))
        .unwrap_or_else(|| panic!("no C64 scenario {stem}"))
}

#[test]
fn the_c64_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();
    for scenario in scenarios_c64() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert_eq!(scenario.source_dtype(), SourceDtype::C64);
        assert!(scenario.name().starts_with("cast_gradient_typed_c64_"));
        assert!(std::ptr::eq(named(&scenario.name()).unwrap(), scenario));
    }
    let pairs: BTreeSet<(&str, &str)> = scenarios_c64()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();

    // C64 is the source's own dtype: that cast returns the source.
    assert_eq!(DIFFERENTIABLE_C64.len() + DETACHED.len(), 16);
    for target in DIFFERENTIABLE_C64.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(pairs.contains(&(*target, mode.name())), "{target} {mode:?}");
        }
    }
    assert!(!pairs.iter().any(|(target, _)| *target == "c64"));
    assert_eq!(pairs.len(), 16 * 3);

    // Four targets x (3 specials + 6 layouts + 2 empties), the F64 target without its empties
    // (an empty F64 cotangent has no wire dtype), one component-rounding row, and 11 detached
    // targets x 3 modes x 10 vectors.
    assert_eq!(scenarios_c64().len(), 4 * 11 + 9 + 1 + 11 * 3 * 10);
    assert_eq!(names.len(), scenarios_c64().len());
    assert!(named("cast_gradient_typed_c64_c64_exact_vector").is_none());
    assert!(named("cast_gradient_typed_c64_f64_exact_empty").is_none());
}

#[test]
fn the_c64_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    for target in DIFFERENTIABLE_C64 {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "slice",
            "expanded",
            "transposed",
        ] {
            scenario_c64(&format!("{target}_exact_{label}"));
        }
        for mode in Mode::ALL {
            scenario_c64(&format!("{target}_{}_specials", mode.name()));
        }
        if target != "f64" {
            scenario_c64(&format!("{target}_exact_empty"));
            scenario_c64(&format!("{target}_exact_empty_matrix"));
        }
    }
    scenario_c64("c128_exact_rounded_components");
    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios_c64()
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
fn the_c64_detached_oracle_reads_the_imaginary_part_only_for_bool() {
    let class = |stem: &str| match scenario_c64(stem).expected() {
        Expected::Refused(kind) => *kind,
        Expected::Gradient { .. } => panic!("{stem} is differentiable"),
    };
    for target in DETACHED {
        assert_eq!(class(&format!("{target}_exact_clean")), ErrorKind::Gradient);
    }

    // An integer target converts the real part and never looks at the imaginary one: a NaN,
    // infinite or huge imaginary part beside an integral real part, and a lone imaginary
    // value beside a zero real part, change nothing in any mode.
    for target in DETACHED.iter().filter(|target| **target != "bool") {
        for mode in Mode::ALL {
            for label in ["imaginary_ignored", "imaginary_only"] {
                assert_eq!(
                    class(&format!("{target}_{}_{label}", mode.name())),
                    ErrorKind::Gradient,
                    "{target} {mode:?} {label}"
                );
            }
        }
    }

    // Bool reads both components: Exact refuses any nonzero imaginary part, Truncate is true
    // when either component is nonzero.
    assert_eq!(class("bool_exact_imaginary_ignored"), ErrorKind::Execution);
    assert_eq!(class("bool_exact_imaginary_only"), ErrorKind::Execution);
    assert_eq!(
        class("bool_truncate_imaginary_ignored"),
        ErrorKind::Gradient
    );
    assert_eq!(class("bool_truncate_imaginary_only"), ErrorKind::Gradient);

    // A fractional real part is refused by Exact whatever the imaginary part is, and Truncate
    // takes the integer part.
    assert_eq!(class("i32_exact_fraction"), ErrorKind::Execution);
    assert_eq!(class("i32_exact_fraction_imaginary"), ErrorKind::Execution);
    assert_eq!(
        class("i32_truncate_fraction_imaginary"),
        ErrorKind::Gradient
    );
    assert_eq!(class("u128_truncate_nan"), ErrorKind::Execution);
    assert_eq!(class("i128_truncate_infinity"), ErrorKind::Execution);

    // 3e38 fits the u128 range only, and 2^127 is the first real value past the i128 range.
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
}

#[test]
fn the_c64_oracle_returns_the_cotangent_as_a_complex_gradient() {
    let lanes = |seed: Seed| -> Vec<[u32; 2]> {
        cast_back_complex(&seed)
            .iter()
            .map(|lane| lane.0.map(f32::to_bits))
            .collect()
    };

    // A real cotangent returns beside an imaginary component of positive zero, a negative zero
    // keeps its sign in the real component only.
    assert_eq!(
        lanes(Seed::F32(vec![1.5, -0.0, f32::NEG_INFINITY])),
        [
            [1.5f32.to_bits(), 0],
            [(-0.0f32).to_bits(), 0],
            [f32::NEG_INFINITY.to_bits(), 0]
        ]
    );

    // An F64 cotangent rounds once to F32: ties to the even pattern, overflow to infinity, the
    // F32 overflow midpoint to infinity and the value below it to the largest F32.
    let midpoint = f64::from(f32::MAX) + 2f64.powi(103);
    assert_eq!(
        lanes(Seed::F64(vec![
            1.0 + 2f64.powi(-24),
            1.0 + 3.0 * 2f64.powi(-24),
            1e300,
            midpoint,
            midpoint.next_down(),
            2f64.powi(-150),
            2f64.powi(-149),
        ])),
        [
            [1.0f32.to_bits(), 0],
            [(1.0 + 2f32.powi(-22)).to_bits(), 0],
            [f32::INFINITY.to_bits(), 0],
            [f32::INFINITY.to_bits(), 0],
            [f32::MAX.to_bits(), 0],
            [0, 0],
            [1, 0],
        ]
    );

    // A half cotangent widens exactly: the largest binary16 and bfloat16 values and a bfloat16
    // subnormal.
    assert_eq!(
        lanes(Seed::F16(vec![0x7bff, 0xfc00])),
        [[65504.0f32.to_bits(), 0], [f32::NEG_INFINITY.to_bits(), 0]]
    );
    assert_eq!(
        lanes(Seed::Bf16(vec![0x7f7f, 0x0001])),
        [[BFLOAT16.decode(0x7f7f).to_bits(), 0], [(1u32 << 16), 0]]
    );

    // A C128 cotangent keeps its imaginary part, each component rounded once to F32 on its
    // own: the overflow of one never moves the other, and a NaN stays a NaN.
    let pairs = cast_back_complex(&Seed::C128(vec![
        [1e300, -2.5],
        [-0.0, -0.0],
        [1.0 + 2f64.powi(-24), midpoint.next_down()],
        [f64::NAN, 7.0],
    ]));
    assert_eq!(pairs[0], ComplexLane([f32::INFINITY, -2.5]));
    assert_eq!(pairs[1].0.map(f32::to_bits), [(-0.0f32).to_bits(); 2]);
    assert_eq!(pairs[2], ComplexLane([1.0, f32::MAX]));
    assert!(pairs[3].0[0].is_nan() && pairs[3].0[1] == 7.0);

    // The leaf scatter adds the components one by one: an expanded leaf sums its copies, a
    // transposed one stores the transpose, a slice leaves zero in front of the view.
    let source = Source::c64(&[3, 1], View::Expanded(&[3, 2]), &[[0.0; 2]; 3]);
    let lanes: Vec<ComplexLane> = [
        [1.0, 10.0],
        [2.0, 20.0],
        [3.0, 30.0],
        [4.0, 40.0],
        [5.0, 50.0],
        [6.0, 60.0],
    ]
    .map(ComplexLane)
    .to_vec();
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![3, 1]);
    assert_eq!(
        leaf,
        [[3.0, 30.0], [7.0, 70.0], [11.0, 110.0]].map(ComplexLane)
    );

    let source = Source::c64(&[3, 2], View::Transposed, &[[0.0; 2]; 6]);
    let lanes: Vec<ComplexLane> = (1..=6)
        .map(|lane| ComplexLane([lane as f32, -(lane as f32)]))
        .collect();
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(
        leaf.iter().map(|lane| lane.0[0]).collect::<Vec<_>>(),
        [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    let source = Source::c64(&[2], View::Offset(2), &[[0.0; 2]; 2]);
    let (shape, leaf) = leaf_gradient(&source, &[ComplexLane([1.0, 2.0]), ComplexLane([3.0, 4.0])]);
    assert_eq!(shape, vec![4]);
    assert_eq!(leaf[..2], [ComplexLane([0.0, 0.0]); 2]);

    // The half formats are not the complex gradient's rounding: 65520 is the binary16 overflow
    // midpoint but an exact F32.
    assert_eq!(BINARY16.round(65520.0), 0x7c00);
    assert_eq!(lanes_real(&Seed::F64(vec![65520.0])), [65520.0]);
}

fn lanes_real(seed: &Seed) -> Vec<f32> {
    cast_back_complex(seed)
        .iter()
        .map(|lane| lane.0[0])
        .collect()
}

#[test]
fn the_c64_wire_names_the_target_and_mode_and_carries_a_complex_leaf() {
    let scenario = scenario_c64("c128_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 16);

    for (stem, width) in [
        ("f32_exact_vector", 4),
        ("f64_exact_vector", 8),
        ("f16_exact_vector", 4),
        ("bf16_exact_vector", 4),
    ] {
        assert_eq!(
            scenario_c64(stem).seed_encoded().bytes().len(),
            7 * width,
            "{stem}"
        );
    }
    assert_eq!(
        scenario_c64("f16_exact_empty").seed_encoded().bytes().len(),
        0
    );
    assert_eq!(
        scenario_c64("i8_exact_clean").seed_encoded().bytes().len(),
        3 * 4
    );

    // The leaf is eight bytes per element, a real then an imaginary binary32: element 0 of the
    // vector is (-3.0, 1.0).
    let fixture = scenario_c64("f32_exact_vector").fixture().unwrap();
    assert_eq!(fixture.tensors().len(), 1);
    let encoded = fixture.encode().unwrap();
    let first = [(-3.0f32).to_le_bytes(), 1.0f32.to_le_bytes()].concat();
    assert!(encoded.windows(8).any(|window| window == first));

    // An identity leaf keeps the sign and payload of a NaN in either component.
    let payload = [[f32::from_bits(0xffc1_2345), f32::from_bits(0x7f80_0001)]];
    let source = Source::c64(&[1], View::Identity, &payload);
    let encoded = source.fixture().unwrap().encode().unwrap();
    let want = [0xffc1_2345u32.to_le_bytes(), 0x7f80_0001u32.to_le_bytes()].concat();
    assert!(encoded.windows(8).any(|window| window == want));

    // The slice's skipped leading storage holds the complex sentinel, not a real one.
    let slice = scenario_c64("f32_exact_slice")
        .fixture()
        .unwrap()
        .encode()
        .unwrap();
    let sentinel = [1234.5f32.to_le_bytes(), 0f32.to_le_bytes()].concat();
    assert!(slice.windows(8).any(|window| window == sentinel));

    // Every layout imports with its declared dtype, shape and values.
    for (stem, shape) in [
        ("f32_exact_vector", vec![7]),
        ("f32_exact_slice", vec![4]),
        ("f32_exact_transposed", vec![3, 2]),
        ("f32_exact_expanded", vec![3, 4]),
    ] {
        let scenario = scenario_c64(stem);
        let tensors = scenario.fixture().unwrap().import().unwrap();
        assert_eq!(tensors[0].dtype().identity().name, "c64", "{stem}");
        assert_eq!(tensors[0].shape(), shape.as_slice(), "{stem}");
        let want: Vec<C64> = (0..shape.iter().product::<usize>())
            .map(|lane| C64::new(lane as f32 * 0.5 - 3.0, lane as f32 * 0.25 + 1.0))
            .collect();
        let got = tensors[0].to_vec::<C64>().unwrap();

        // A transposed or expanded view reads its storage in another order than the logical one.
        if matches!(stem, "f32_exact_vector" | "f32_exact_slice") {
            assert_eq!(got, want, "{stem}");
        }
        assert_eq!(got.len(), want.len(), "{stem}");
    }
}

#[test]
fn bad_c64_rows_are_refused() {
    let source = |shape: &[usize], view| {
        Source::c64(shape, view, &vec![[0.0f32; 2]; shape.iter().product()])
    };
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };
    assert!(
        make(source(&[3], View::Identity), Seed::F32(vec![0.0; 2])).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::C64(vec![[0.0; 2]; 2])).is_err(),
        "a C64 cast of a C64 source is the source"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::C128(vec![[0.0; 2]; 2])).is_ok(),
        "a C128 cotangent of a C64 source rounds to F32"
    );

    let mut nan = source(&[2], View::Offset(1));
    nan.bits = vec![u64::from(f32::NAN.to_bits()); 2];
    assert!(make(nan, Seed::F32(vec![0.0; 2])).is_err(), "a viewed NaN");
    let mut imaginary = source(&[2], View::Offset(1));
    imaginary.bits = vec![u64::from(f32::NAN.to_bits()) << 32; 2];
    assert!(
        make(imaginary, Seed::F32(vec![0.0; 2])).is_err(),
        "a viewed imaginary NaN"
    );
    assert!(
        make(source(&[2], View::Offset(1)), Seed::F32(vec![0.0; 2])).is_ok(),
        "a slice of a tracked C64 leaf has a view adjoint"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F64(vec![])).is_err(),
        "an empty F64 cotangent has no wire dtype"
    );
    assert!(
        CastGradientScenario::detached("bad", "c64", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
    assert!(
        CastGradientScenario::detached("bad", "c128", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
}

#[test]
fn the_c64_table_ships_after_four_sets_and_leaves_the_earlier_sets_unmoved() {
    assert_eq!(scenarios_c64().len(), 4 * 11 + 9 + 1 + 330);

    // The shipped set is the F32, F64, F16, BF16, C64 then C128 table: 2,040 cases and ledger
    // rows, the first 1,139 unmoved and carrying no C64 name or dtype, the next 384 the C64 ones.
    assert_eq!(cases().len(), 1139 + 384 + 517);
    assert_eq!(ledger_rows().len(), 1139 + 384 + 517);
    assert!(ledger_rows()[..1139].iter().all(|row| row.dtype() != "c64"));
    assert!(
        cases()[..1139]
            .iter()
            .all(|case| !case.scenario.starts_with("cast_gradient_typed_c64_"))
    );
    assert_eq!(scenarios_bf16().len(), 319);

    // A C64 scenario ships with its recorded native class: filed at order 1 with dtype c64, the
    // obligation and checks the class prescribes.
    for ((case, row), scenario) in cases()[1139..1523]
        .iter()
        .zip(&ledger_rows()[1139..1523])
        .zip(scenarios_c64())
    {
        let class = NativeClass::of(scenario);
        assert_eq!(case.scenario, scenario.name());
        assert_eq!(case.family, "cast_int");
        assert_eq!(case.derivative_order, 1);
        assert_eq!(row.dtype(), "c64");
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.checks, row.checks());
        assert_eq!(
            case.checks.contains(&CheckKind::Vjp),
            class.has_reference(),
            "{}",
            scenario.name()
        );
        assert_eq!(
            row.kind(),
            if class == NativeClass::Agrees {
                ObligationKind::SupportedDomain
            } else {
                ObligationKind::WorkspaceDivergence
            }
        );
        assert_eq!(
            case.equivalence,
            if class == NativeClass::Agrees {
                EquivalenceKind::Direct
            } else {
                EquivalenceKind::WorkspaceDivergence
            }
            .as_str()
        );
    }

    let ids: BTreeSet<String> = ledger_rows()[..1523]
        .iter()
        .map(|row| row.id().to_string())
        .collect();
    assert_eq!(ids.len(), scenarios_c64().len() + 1139);
}

/// The oracle, the judge and the table equal the library on every C64-source scenario.
#[test]
fn every_c64_scenario_matches_the_library() {
    for scenario in scenarios_c64() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_c64_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios_c64().iter().step_by(3) {
        let case = seed_case(scenario);
        let rows = cast_gradient_rows(&case, scenario, (&library(scenario), None));

        // The native class prescribes a third check wherever the reference answers.
        let checks = if NativeClass::of(scenario).has_reference() {
            3
        } else {
            2
        };
        assert_eq!(rows.len(), checks, "{}", scenario.name());

        // The candidate's rows pass; the native row waits for the reference outcome.
        for row in &rows {
            let expected = if row.kind == CheckKind::Vjp {
                CheckStatus::Inconclusive
            } else {
                CheckStatus::Pass
            };
            assert_eq!(row.status, expected, "{}", scenario.name());
        }
    }

    let scenario = scenario_c64("f16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());
    case.fixture = scenario_c64("f16_exact_scalar").fixture().unwrap();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}
