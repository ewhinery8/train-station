//! The native classes of the C128-source cast gradient: each class holds on its own native
//! answer and on no other, a C128 leaf has no double-rounding class, and a native gradient
//! that loses or corrupts a component or a binary64 word is outside `Agrees`. The
//! observation itself runs in `tests_native`.
use super::super::scenarios_c128::scenarios_c128;
use super::super::{CastGradientScenario, NativeClass};
use crate::correctness::cast_gradient_typed::tests::c128::scenario_c128;
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::cast_gradient_typed::tests::tests_native::setup_refusal;
use crate::worker::{EncodedTensor, GradSlot, WorkerOutcome};

/// The library's outcome for `scenario` with its gradient bytes passed through `edit`.
fn edited(scenario: &CastGradientScenario, edit: impl FnOnce(&[u8]) -> Vec<u8>) -> WorkerOutcome {
    let WorkerOutcome::Checked {
        outputs,
        grads,
        paths,
    } = library(scenario)
    else {
        panic!("a checked outcome");
    };
    let [GradSlot::Defined(grad)] = grads.as_slice() else {
        panic!("a defined gradient");
    };
    let bytes = edit(grad.bytes());

    WorkerOutcome::Checked {
        outputs,
        grads: vec![GradSlot::Defined(EncodedTensor::new(
            grad.shape().to_vec(),
            bytes,
        ))],
        paths,
    }
}

/// The C128-source classes hold on their own native answer and on no other. A native gradient
/// at C64 width (eight bytes a lane), one whose imaginary part is not positive zero on a real
/// target, a C64-cotangent gradient that drops its imaginary part and an F64-cotangent gradient
/// rounded through binary32 are outside `Agrees`.
#[test]
fn the_c128_class_check_accepts_only_its_own_native_answer() {
    for target in ["f32", "f64", "f16", "bf16", "c64"] {
        let scenario = scenario_c128(&format!("{target}_exact_vector"));
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees);
        assert!(NativeClass::Agrees.holds(scenario, &library(scenario)));
        assert!(!NativeClass::Agrees.holds(scenario, &setup_refusal()));
    }

    let real = scenario_c128("f32_exact_vector");
    let narrowed = edited(real, |bytes| {
        bytes
            .chunks(16)
            .flat_map(|lane| {
                let part = |at: usize| {
                    let word = f64::from_le_bytes(lane[at..at + 8].try_into().unwrap());
                    (word as f32).to_le_bytes()
                };
                [part(0), part(8)].concat()
            })
            .collect()
    });
    assert!(!NativeClass::Agrees.holds(real, &narrowed));

    for imaginary in [1.0f64, -0.0] {
        let moved = edited(real, |bytes| {
            let mut bytes = bytes.to_vec();
            bytes[8..16].copy_from_slice(&imaginary.to_le_bytes());
            bytes
        });
        assert!(!NativeClass::Agrees.holds(real, &moved), "{imaginary}");
    }

    let complex = scenario_c128("c64_exact_vector");
    let dropped = edited(complex, |bytes| {
        let mut bytes = bytes.to_vec();
        for lane in bytes.chunks_mut(16) {
            lane[8..16].copy_from_slice(&0.0f64.to_le_bytes());
        }
        bytes
    });
    assert!(!NativeClass::Agrees.holds(complex, &dropped));

    let exact = scenario_c128("f64_exact_exact_f64");
    let rounded = edited(exact, |bytes| {
        let mut bytes = bytes.to_vec();
        for lane in bytes.chunks_mut(16) {
            let word = f64::from_le_bytes(lane[..8].try_into().unwrap());
            lane[..8].copy_from_slice(&f64::from(word as f32).to_le_bytes());
        }
        bytes
    });
    assert!(!NativeClass::Agrees.holds(exact, &rounded));

    let truncating = scenario_c128("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));
    assert!(!NativeClass::NoGradient.holds(truncating, &library(real)));

    let exact = scenario_c128("i32_exact_fraction");
    let wide = scenario_c128("u128_truncate_clean");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert_eq!(NativeClass::of(wide), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(wide, &no_gradient));
}

/// Every cotangent widens exactly to a C128 leaf (an F32, F16, BF16 or F64 value is held by an
/// F64 component, and a C64 component widens on its own), so no C128-source row has a two-step
/// expectation and none is a double-rounding row.
#[test]
fn a_c128_leaf_has_no_double_rounding_class() {
    for scenario in scenarios_c128() {
        assert!(
            scenario.narrowed_through_f32().is_none(),
            "{}",
            scenario.name()
        );
        assert_ne!(
            NativeClass::of(scenario),
            NativeClass::DoubleRounds,
            "{}",
            scenario.name()
        );
    }
}
