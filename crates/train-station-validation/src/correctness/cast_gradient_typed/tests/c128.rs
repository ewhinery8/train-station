//! The C128-source table, oracle and judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives, the complex F64 leaf and
//! gradient lane, the executor routing and the C128 table's place after the five earlier shipped
//! ones.
use std::collections::BTreeSet;

use train_station::{C128, ErrorKind};

use super::super::oracle::{WideComplexLane, cast_back_wide_complex, leaf_gradient};
use super::super::scenarios::DETACHED;
use super::super::scenarios_c128::{DIFFERENTIABLE_C128, scenarios_c128};
use super::super::seeds::{cases, ledger_rows, seed_case};
use super::super::{
    CastGradientScenario, Expected, NativeClass, Seed, Source, SourceDtype, View, named,
};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus, EquivalenceKind, ObligationKind};

pub(in super::super) fn scenario_c128(stem: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_c128_{stem}"))
        .unwrap_or_else(|| panic!("no C128 scenario {stem}"))
}

#[test]
fn the_c128_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();
    for scenario in scenarios_c128() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert_eq!(scenario.source_dtype(), SourceDtype::C128);
        assert!(scenario.name().starts_with("cast_gradient_typed_c128_"));
        assert!(std::ptr::eq(named(&scenario.name()).unwrap(), scenario));
    }
    let pairs: BTreeSet<(&str, &str)> = scenarios_c128()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();

    // C128 is the source's own dtype: that cast returns the source, so 15 targets appear.
    assert_eq!(DIFFERENTIABLE_C128.len() + DETACHED.len(), 16);
    for target in DIFFERENTIABLE_C128.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(pairs.contains(&(*target, mode.name())), "{target} {mode:?}");
        }
    }
    assert!(!pairs.iter().any(|(target, _)| *target == "c128"));
    assert_eq!(pairs.len(), 16 * 3);

    // Four targets x (3 specials + 6 layouts + 2 empties), the F64 target without its empties
    // (an empty F64 cotangent has no wire dtype), two component rows, and 11 detached targets
    // x 3 modes x 14 vectors.
    assert_eq!(scenarios_c128().len(), 4 * 11 + 9 + 2 + 11 * 3 * 14);
    assert_eq!(names.len(), scenarios_c128().len());
    assert!(named("cast_gradient_typed_c128_c128_exact_vector").is_none());
    assert!(named("cast_gradient_typed_c128_f64_exact_empty").is_none());
}

#[test]
fn the_c128_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    for target in DIFFERENTIABLE_C128 {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "slice",
            "expanded",
            "transposed",
        ] {
            scenario_c128(&format!("{target}_exact_{label}"));
        }
        for mode in Mode::ALL {
            scenario_c128(&format!("{target}_{}_specials", mode.name()));
        }
        if target != "f64" {
            scenario_c128(&format!("{target}_exact_empty"));
            scenario_c128(&format!("{target}_exact_empty_matrix"));
        }
    }
    scenario_c128("c64_exact_widened_components");
    scenario_c128("f64_exact_exact_f64");
    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios_c128()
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
fn the_c128_detached_oracle_reads_the_real_f64_part_and_the_imaginary_one_only_for_bool() {
    let class = |stem: &str| match scenario_c128(stem).expected() {
        Expected::Refused(kind) => *kind,
        Expected::Gradient { .. } => panic!("{stem} is differentiable"),
    };
    for target in DETACHED {
        assert_eq!(class(&format!("{target}_exact_clean")), ErrorKind::Gradient);
    }

    // An integer target never looks at the imaginary part, in any mode.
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
    assert_eq!(class("bool_truncate_imaginary_only"), ErrorKind::Gradient);
    assert_eq!(class("i32_exact_fraction_imaginary"), ErrorKind::Execution);
    assert_eq!(
        class("i32_truncate_fraction_imaginary"),
        ErrorKind::Gradient
    );
    assert_eq!(class("u128_truncate_nan"), ErrorKind::Execution);
    assert_eq!(class("i128_truncate_infinity"), ErrorKind::Execution);

    // The real part is an F64: 2^53 + 2 is an integer an F32 could not hold, 2^63 is the first
    // value past the I64 range, 2^64 the first past U64, 2^127 the first past I128, 1e300 past
    // every integer; 3e38 fits U128 only.
    assert_eq!(class("i64_exact_edge53"), ErrorKind::Gradient);
    assert_eq!(class("i64_exact_edge63"), ErrorKind::Execution);
    assert_eq!(class("i64_saturate_edge63"), ErrorKind::Gradient);
    assert_eq!(class("u64_exact_edge63"), ErrorKind::Gradient);
    assert_eq!(class("u64_exact_edge64"), ErrorKind::Execution);
    assert_eq!(class("u64_saturate_edge64"), ErrorKind::Gradient);
    assert_eq!(class("i128_exact_edge127"), ErrorKind::Execution);
    assert_eq!(class("u128_exact_edge127"), ErrorKind::Gradient);
    assert_eq!(class("u128_exact_large"), ErrorKind::Gradient);
    assert_eq!(class("i128_exact_large"), ErrorKind::Execution);
    assert_eq!(class("u128_exact_huge"), ErrorKind::Execution);
    assert_eq!(class("u128_saturate_huge"), ErrorKind::Gradient);
    assert_eq!(class("i8_saturate_negative"), ErrorKind::Gradient);
    assert_eq!(class("u8_exact_negative"), ErrorKind::Execution);
}

#[test]
fn the_c128_oracle_returns_the_cotangent_as_an_unrounded_complex_gradient() {
    let lanes = |seed: Seed| -> Vec<[u64; 2]> {
        cast_back_wide_complex(&seed)
            .iter()
            .map(|lane| lane.0.map(f64::to_bits))
            .collect()
    };
    let one = 1.0f64.to_bits();

    // A real cotangent returns beside an imaginary component of positive zero; a negative zero
    // keeps its sign in the real component only.
    assert_eq!(
        lanes(Seed::F32(vec![1.0, -0.0, f32::NEG_INFINITY])),
        [
            [one, 0],
            [(-0.0f64).to_bits(), 0],
            [f64::NEG_INFINITY.to_bits(), 0]
        ]
    );

    // An F64 cotangent is itself: nothing rounds, not even a value an F32 step would move.
    let midpoint = f64::from(f32::MAX) + 2f64.powi(103);
    let exact = [1.0 + 2f64.powi(-40), 1e300, midpoint, f64::from_bits(1)];
    assert_eq!(
        lanes(Seed::F64(exact.to_vec())),
        exact.map(|value| [value.to_bits(), 0])
    );

    // A half widens exactly.
    assert_eq!(
        lanes(Seed::F16(vec![0x7bff, 0xfc00])),
        [[65504.0f64.to_bits(), 0], [f64::NEG_INFINITY.to_bits(), 0]]
    );

    // A C64 cotangent widens each component exactly, the imaginary one kept: a component never
    // moves another, and a NaN stays a NaN.
    let pairs = cast_back_wide_complex(&Seed::C64(vec![
        [1.5, -2.5],
        [-0.0, -0.0],
        [f32::MAX, f32::from_bits(1)],
        [f32::NAN, 7.0],
    ]));
    assert_eq!(pairs[0], WideComplexLane([1.5, -2.5]));
    assert_eq!(pairs[1].0.map(f64::to_bits), [(-0.0f64).to_bits(); 2]);
    assert_eq!(
        pairs[2],
        WideComplexLane([f64::from(f32::MAX), 2f64.powi(-149)])
    );
    assert!(pairs[3].0[0].is_nan() && pairs[3].0[1] == 7.0);

    // The leaf scatter adds the components one by one: an expanded leaf sums its copies, a
    // transposed one stores the transpose, a slice leaves zero in front of the view.
    let source = Source::c128(&[3, 1], View::Expanded(&[3, 2]), &[[0.0; 2]; 3]);
    let lanes: Vec<WideComplexLane> = [
        [1.0, 10.0],
        [2.0, 20.0],
        [3.0, 30.0],
        [4.0, 40.0],
        [5.0, 50.0],
        [6.0, 60.0],
    ]
    .map(WideComplexLane)
    .to_vec();
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![3, 1]);
    assert_eq!(
        leaf,
        [[3.0, 30.0], [7.0, 70.0], [11.0, 110.0]].map(WideComplexLane)
    );

    let source = Source::c128(&[3, 2], View::Transposed, &[[0.0; 2]; 6]);
    let lanes: Vec<WideComplexLane> = (1..=6)
        .map(|lane| WideComplexLane([f64::from(lane), -f64::from(lane)]))
        .collect();
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(
        leaf.iter().map(|lane| lane.0[0]).collect::<Vec<_>>(),
        [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );

    let source = Source::c128(&[2], View::Offset(2), &[[0.0; 2]; 2]);
    let lanes = [WideComplexLane([1.0, 2.0]), WideComplexLane([3.0, 4.0])];
    let (shape, leaf) = leaf_gradient(&source, &lanes);
    assert_eq!(shape, vec![4]);
    assert_eq!(leaf[..2], [WideComplexLane([0.0, 0.0]); 2]);
}

#[test]
fn the_c128_wire_names_the_target_and_mode_and_carries_a_complex_f64_leaf() {
    let scenario = scenario_c128("c64_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 8);

    for (stem, width) in [
        ("f32_exact_vector", 4),
        ("f64_exact_vector", 8),
        ("f16_exact_vector", 4),
        ("bf16_exact_vector", 4),
    ] {
        assert_eq!(
            scenario_c128(stem).seed_encoded().bytes().len(),
            7 * width,
            "{stem}"
        );
    }

    assert_eq!(
        scenario_c128("f16_exact_empty")
            .seed_encoded()
            .bytes()
            .len(),
        0
    );

    // The leaf is sixteen bytes per element, a real then an imaginary binary64: element 0 of the
    // vector is (-3 + 2^-40, 1.0).
    let fixture = scenario_c128("f32_exact_vector").fixture().unwrap();
    assert_eq!(fixture.tensors().len(), 1);
    let encoded = fixture.encode().unwrap();
    let first = [(-3.0 + 2f64.powi(-40)).to_le_bytes(), 1.0f64.to_le_bytes()].concat();
    assert!(encoded.windows(16).any(|window| window == first));

    // An identity leaf keeps the sign and payload of a NaN in either component, and a value
    // an F32 component could not hold.
    let payload = [[f64::from_bits(0xfff8_0000_1234_5678), f64::from_bits(1)]];
    let source = Source::c128(&[1], View::Identity, &payload);
    let encoded = source.fixture().unwrap().encode().unwrap();
    let want = [0xfff8_0000_1234_5678u64.to_le_bytes(), 1u64.to_le_bytes()].concat();
    assert!(encoded.windows(16).any(|window| window == want));

    // The slice's skipped leading storage holds the complex sentinel, not a real one.
    let slice = scenario_c128("f32_exact_slice")
        .fixture()
        .unwrap()
        .encode()
        .unwrap();
    let sentinel = [1234.5f64.to_le_bytes(), 0f64.to_le_bytes()].concat();
    assert!(slice.windows(16).any(|window| window == sentinel));

    // Every layout imports with its declared dtype, shape and values.
    for (stem, shape) in [
        ("f32_exact_vector", vec![7]),
        ("f32_exact_slice", vec![4]),
        ("f32_exact_transposed", vec![3, 2]),
        ("f32_exact_expanded", vec![3, 4]),
    ] {
        let tensors = scenario_c128(stem).fixture().unwrap().import().unwrap();
        assert_eq!(tensors[0].dtype().identity().name, "c128", "{stem}");
        assert_eq!(tensors[0].shape(), shape.as_slice(), "{stem}");
        let got = tensors[0].to_vec::<C128>().unwrap();
        assert_eq!(got.len(), shape.iter().product::<usize>(), "{stem}");

        // A transposed or expanded view reads its storage in another order than the logical one.
        if matches!(stem, "f32_exact_vector" | "f32_exact_slice") {
            let want: Vec<C128> = (0..got.len())
                .map(|lane| {
                    C128::new(
                        lane as f64 * 0.5 - 3.0 + 2f64.powi(-40),
                        lane as f64 * 0.25 + 1.0,
                    )
                })
                .collect();
            assert_eq!(got, want, "{stem}");
        }
    }
}

#[test]
fn bad_c128_rows_are_refused() {
    let source = |shape: &[usize], view| {
        Source::c128(shape, view, &vec![[0.0f64; 2]; shape.iter().product()])
    };
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };

    assert!(
        make(source(&[3], View::Identity), Seed::F32(vec![0.0; 2])).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::C128(vec![[0.0; 2]; 2])).is_err(),
        "a C128 cast of a C128 source is the source"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::C64(vec![[0.0; 2]; 2])).is_ok(),
        "a C64 cotangent of a C128 source widens"
    );

    for component in 0..2 {
        let mut nan = source(&[2], View::Offset(1));
        nan.bits = vec![f64::NAN.to_bits(); 4];
        nan.bits[component] = 0;
        nan.bits[2 + component] = 0;
        assert!(
            make(nan, Seed::F32(vec![0.0; 2])).is_err(),
            "a viewed NaN in component {component}"
        );
    }

    assert!(
        make(source(&[2], View::Offset(1)), Seed::F32(vec![0.0; 2])).is_ok(),
        "a slice of a tracked C128 leaf has a view adjoint"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F64(vec![])).is_err(),
        "an empty F64 cotangent has no wire dtype"
    );

    for target in ["c64", "c128"] {
        assert!(
            CastGradientScenario::detached(
                "bad",
                target,
                (Mode::Exact, source(&[1], View::Identity))
            )
            .is_err()
        );
    }
}

#[test]
fn the_c128_table_ships_last_and_leaves_the_earlier_sets_unmoved() {
    assert_eq!(scenarios_c128().len(), 4 * 11 + 9 + 2 + 462);

    // The shipped set is the F32, F64, F16, BF16, C64 then C128 table: 2,040 cases and ledger
    // rows, the first 1,523 unmoved and carrying no C128 name or dtype.
    assert_eq!(cases().len(), 1523 + 517);
    assert_eq!(ledger_rows().len(), 1523 + 517);
    assert!(
        ledger_rows()[..1523]
            .iter()
            .all(|row| row.dtype() != "c128")
    );
    assert!(
        cases()[..1523]
            .iter()
            .all(|case| !case.scenario.starts_with("cast_gradient_typed_c128_"))
    );

    // A C128 scenario ships with its recorded native class: filed at order 1 with dtype c128,
    // the obligation and checks the class prescribes.
    for ((case, row), scenario) in cases()[1523..]
        .iter()
        .zip(&ledger_rows()[1523..])
        .zip(scenarios_c128())
    {
        let class = NativeClass::of(scenario);
        assert_eq!(case.scenario, scenario.name());
        assert_eq!(case.family, "cast_int");
        assert_eq!(case.derivative_order, 1);
        assert_eq!(row.dtype(), "c128");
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

    let ids: BTreeSet<String> = ledger_rows()
        .iter()
        .map(|row| row.id().to_string())
        .collect();
    assert_eq!(ids.len(), scenarios_c128().len() + 1523);
}

/// The oracle, the judge and the table equal the library on every C128-source scenario.
#[test]
fn every_c128_scenario_matches_the_library() {
    for scenario in scenarios_c128() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_c128_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios_c128().iter().step_by(3) {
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

    let scenario = scenario_c128("f16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());
    case.fixture = scenario_c128("f16_exact_scalar").fixture().unwrap();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}
