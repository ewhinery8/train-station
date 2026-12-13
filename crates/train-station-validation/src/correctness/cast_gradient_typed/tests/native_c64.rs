//! The native classes of the C64-source cast gradient: each class holds on its own native
//! answer and on no other, a complex leaf has no double-rounding class, and a native gradient
//! that loses or corrupts a component is outside `Agrees`. The observation itself
//! runs in `tests_native`.
use super::super::scenarios_c64::scenarios_c64;
use super::super::{CastGradientScenario, NativeClass};
use crate::correctness::cast_gradient_typed::tests::c64::scenario_c64;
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

/// The C64-source classes hold on their own native answer and on no other. A native gradient
/// at real width (four bytes a lane), one whose imaginary part is not positive zero on a real
/// target and a C128 gradient that drops its imaginary part are outside `Agrees`.
#[test]
fn the_c64_class_check_accepts_only_its_own_native_answer() {
    for target in ["f32", "f64", "f16", "bf16", "c128"] {
        let scenario = scenario_c64(&format!("{target}_exact_vector"));
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees);
        assert!(NativeClass::Agrees.holds(scenario, &library(scenario)));
        assert!(!NativeClass::Agrees.holds(scenario, &setup_refusal()));
    }

    let real = scenario_c64("f32_exact_vector");
    let narrowed = edited(real, |bytes| {
        bytes
            .chunks(8)
            .flat_map(|lane| lane[..4].to_vec())
            .collect()
    });
    assert!(!NativeClass::Agrees.holds(real, &narrowed));

    let imaginary = edited(real, |bytes| {
        let mut bytes = bytes.to_vec();
        bytes[4..8].copy_from_slice(&1.0f32.to_le_bytes());
        bytes
    });
    assert!(!NativeClass::Agrees.holds(real, &imaginary));

    let negative_zero = edited(real, |bytes| {
        let mut bytes = bytes.to_vec();
        bytes[4..8].copy_from_slice(&(-0.0f32).to_le_bytes());
        bytes
    });
    assert!(!NativeClass::Agrees.holds(real, &negative_zero));

    let dropped = edited(scenario_c64("c128_exact_vector"), |bytes| {
        let mut bytes = bytes.to_vec();
        for lane in bytes.chunks_mut(8) {
            lane[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        }
        bytes
    });
    let complex = scenario_c64("c128_exact_vector");
    assert!(!NativeClass::Agrees.holds(complex, &dropped));

    let truncating = scenario_c64("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));
    assert!(!NativeClass::NoGradient.holds(truncating, &library(real)));

    let exact = scenario_c64("i32_exact_fraction");
    let wide = scenario_c64("u128_truncate_clean");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert_eq!(NativeClass::of(wide), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(wide, &no_gradient));
}

/// A complex leaf's wide cotangent rounds once to F32 on both sides (`c10::complex<float>` is
/// built component by component from the double, and the workspace rounds each component once),
/// so no C64-source row has a two-step expectation and none is a double-rounding row.
#[test]
fn a_c64_leaf_has_no_double_rounding_class() {
    for scenario in scenarios_c64() {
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
