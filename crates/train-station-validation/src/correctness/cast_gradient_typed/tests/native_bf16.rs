//! The native classes of the BF16-source cast gradient: each class holds on its own native
//! answer and on no other, and the double-rounding class is exactly the eight rows whose two
//! roundings differ. The observation itself runs in `tests_native`.
use std::collections::BTreeSet;

use super::super::scenarios_bf16::scenarios_bf16;
use super::super::{CastGradientScenario, NativeClass, named};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::cast_gradient_typed::tests::tests_native::{outcome_with, setup_refusal};
use crate::worker::{GradSlot, WorkerOutcome};

/// The BF16-source classes hold on their own native answer and on no other, and a native
/// gradient left at F32 width (four bytes a lane for a bfloat16 leaf) is outside `Agrees`.
#[test]
fn the_bf16_class_check_accepts_only_its_own_native_answer() {
    let scenario_bf16 =
        |name: &str| named(&format!("cast_gradient_typed_bf16_{name}")).expect("a BF16 table row");
    for target in ["f32", "f64", "f16", "c64", "c128"] {
        let scenario = scenario_bf16(&format!("{target}_exact_vector"));
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees);
        assert!(NativeClass::Agrees.holds(scenario, &library(scenario)));
        assert!(!NativeClass::Agrees.holds(scenario, &setup_refusal()));
    }

    let agrees = scenario_bf16("f32_exact_vector");
    let widened = {
        let WorkerOutcome::Checked {
            outputs,
            grads: _,
            paths,
        } = library(agrees)
        else {
            panic!("a checked outcome");
        };
        WorkerOutcome::Checked {
            outputs,
            grads: vec![GradSlot::Defined(crate::worker::EncodedTensor::new(
                vec![3],
                vec![0; 12],
            ))],
            paths,
        }
    };
    assert!(!NativeClass::Agrees.holds(agrees, &widened));

    let truncating = scenario_bf16("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![crate::worker::EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));

    let exact = scenario_bf16("i32_exact_fraction");
    let wide = scenario_bf16("u128_truncate_clean");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert_eq!(NativeClass::of(wide), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(wide, &no_gradient));
}

/// `c10::BFloat16` is built from a float, so a wide cotangent of a BF16 leaf rounds twice. The
/// class is exactly the eight rows whose two roundings differ on some lane (lane 19 and 83 of
/// the F64 and C128 specials are the cotangent just below the overflow midpoint, which the F32
/// step carries to infinity; the double-rounding rows differ on every lane); it holds on the
/// two-step gradient and on no other, in particular not on the workspace's single rounding.
#[test]
fn the_bf16_double_rounding_class_holds_on_the_two_step_gradient_only() {
    let names: BTreeSet<String> = scenarios_bf16()
        .iter()
        .filter(|scenario| NativeClass::of(scenario) == NativeClass::DoubleRounds)
        .map(CastGradientScenario::name)
        .collect();
    let expected: BTreeSet<String> = ["f64", "c128"]
        .iter()
        .flat_map(|target| {
            [
                "exact_specials",
                "truncate_specials",
                "saturate_specials",
                "exact_double_rounding",
            ]
            .map(|row| format!("cast_gradient_typed_bf16_{target}_{row}"))
        })
        .collect();
    assert_eq!(names, expected);

    for name in &names {
        let scenario = named(name).unwrap();
        let two_step = scenario.narrowed_through_f32().unwrap();
        assert_ne!(&two_step, scenario.expected(), "{name}");

        // The workspace's single rounding is its own expectation, not the native class.
        let single = library(scenario);
        assert!(scenario.judge(&single).values.is_ok(), "{name}");
        assert!(
            !NativeClass::DoubleRounds.holds(scenario, &single),
            "{name}"
        );

        // The two-step gradient is the class and not the workspace's expectation.
        let native = outcome_with(scenario, &two_step);
        assert!(NativeClass::DoubleRounds.holds(scenario, &native), "{name}");
        assert!(!NativeClass::Agrees.holds(scenario, &native), "{name}");
        assert!(!NativeClass::DoubleRounds.holds(scenario, &setup_refusal()));
    }

    // Rows whose roundings coincide have no two-step expectation.
    for stem in [
        "f64_exact_vector",
        "c128_exact_vector",
        "f32_exact_specials",
    ] {
        let scenario = named(&format!("cast_gradient_typed_bf16_{stem}")).unwrap();
        assert!(scenario.narrowed_through_f32().is_none(), "{stem}");
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees, "{stem}");
    }
}
