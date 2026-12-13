//! Planted faults: each mutation of the library's own outcome (or of a scenario's cotangent)
//! must be rejected by the judge, and the unmutated outcome passes.
use train_station::ErrorKind;

use super::super::{CastGradientScenario, Expected, Seed};
use crate::ValidationErrorKind;
use crate::correctness::cast_gradient_typed::tests::{library, scenario_named};
use crate::worker::{EncodedTensor, GradSlot, WorkerOutcome};

fn accepted(scenario: &CastGradientScenario, outcome: &WorkerOutcome) -> bool {
    let verdict = scenario.judge(outcome);

    verdict.state.is_ok() && verdict.values.is_ok()
}

fn gradient_of(outcome: &WorkerOutcome) -> &EncodedTensor {
    let WorkerOutcome::Checked { grads, .. } = outcome else {
        panic!("a checked outcome");
    };
    let [GradSlot::Defined(grad)] = grads.as_slice() else {
        panic!("one defined gradient");
    };

    grad
}

/// The outcome with the gradient replaced.
fn with_gradient(
    outcome: &WorkerOutcome,
    shape: Option<Vec<u64>>,
    bytes: Vec<u8>,
) -> WorkerOutcome {
    let WorkerOutcome::Checked {
        outputs,
        grads,
        paths,
    } = outcome
    else {
        panic!("a checked outcome");
    };
    let [GradSlot::Defined(grad)] = grads.as_slice() else {
        panic!("one defined gradient");
    };

    WorkerOutcome::Checked {
        outputs: outputs.clone(),
        grads: vec![GradSlot::Defined(EncodedTensor::new(
            shape.unwrap_or_else(|| grad.shape().to_vec()),
            bytes,
        ))],
        paths: paths.clone(),
    }
}

fn failure(kind: ErrorKind, atomic: bool) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: ValidationErrorKind::Operation,
        message: String::new(),
        operation_kind: Some(kind),
        mutation_atomic: atomic,
    }
}

#[test]
fn a_gradient_with_one_wrong_lane_or_a_wrong_dtype_or_shape_is_rejected() {
    for name in [
        "f64_exact_specials",
        "f16_exact_specials",
        "c64_exact_specials",
        "c128_exact_vector",
        "bf16_exact_slice",
    ] {
        let scenario = scenario_named(&format!("f32_{name}"));
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{name}");
        let grad = gradient_of(&outcome).clone();

        for lane in 0..grad.bytes().len() / 4 {
            let mut bytes = grad.bytes().to_vec();
            bytes[lane * 4] ^= 1;

            let lane_is_nan =
                f32::from_le_bytes(grad.bytes()[lane * 4..lane * 4 + 4].try_into().unwrap())
                    .is_nan();
            let mutated = with_gradient(&outcome, None, bytes);

            // Any NaN equals any NaN: flipping a payload bit of a NaN lane is no fault.
            assert_eq!(
                accepted(scenario, &mutated),
                lane_is_nan,
                "{name} lane {lane}"
            );
        }

        // The F64 gradient a kept-dtype cast-back would publish.
        let wide: Vec<u8> = grad
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|lane| f64::from(f32::from_le_bytes(*lane)).to_le_bytes())
            .collect();

        assert!(
            !accepted(scenario, &with_gradient(&outcome, None, wide)),
            "{name} f64"
        );
        assert!(
            !accepted(
                scenario,
                &with_gradient(&outcome, None, grad.bytes()[4..].to_vec())
            ),
            "{name} short"
        );
        assert!(
            !accepted(
                scenario,
                &with_gradient(&outcome, Some(vec![1]), grad.bytes().to_vec())
            ),
            "{name} shape"
        );
    }
}

#[test]
fn a_layout_error_is_rejected() {
    // The gradient in the view's shape instead of the storage leaf's, and the transposed
    // gradient left untransposed, differ from the oracle.
    for (name, shape) in [
        ("f64_exact_expanded", vec![3, 4]),
        ("f16_exact_transposed", vec![3, 2]),
    ] {
        let scenario = scenario_named(&format!("f32_{name}"));
        let outcome = library(scenario);
        let grad = gradient_of(&outcome);
        assert!(
            !accepted(
                scenario,
                &with_gradient(&outcome, Some(shape), grad.bytes().to_vec())
            ),
            "{name}"
        );
    }

    let scenario = scenario_named("f32_c64_exact_transposed");
    let outcome = library(scenario);
    let lanes = gradient_of(&outcome).bytes().as_chunks::<4>().0.to_vec();
    let untransposed: Vec<u8> = (0..6).flat_map(|at| lanes[(at % 2) * 3 + at / 2]).collect();
    assert_ne!(untransposed, gradient_of(&outcome).bytes());
    assert!(!accepted(
        scenario,
        &with_gradient(&outcome, None, untransposed)
    ));
}

#[test]
fn a_missing_defined_or_foreign_gradient_state_is_rejected() {
    let scenario = scenario_named("f32_c64_exact_vector");
    let outcome = library(scenario);

    let WorkerOutcome::Checked { outputs, paths, .. } = &outcome else {
        panic!("checked")
    };

    for grads in [
        vec![GradSlot::Unused],
        vec![],
        vec![GradSlot::Unused, GradSlot::Unused],
    ] {
        let missing = WorkerOutcome::Checked {
            outputs: outputs.clone(),
            grads,
            paths: paths.clone(),
        };

        assert!(!accepted(scenario, &missing));
    }

    // The result in the wrong dtype (an F32 result, four bytes a lane, instead of C64).
    let narrow = WorkerOutcome::Checked {
        outputs: vec![EncodedTensor::new(
            outputs[0].shape().to_vec(),
            vec![0; 7 * 4],
        )],
        grads: vec![GradSlot::Defined(gradient_of(&outcome).clone())],
        paths: Vec::new(),
    };
    assert!(!accepted(scenario, &narrow));
    assert!(!accepted(scenario, &failure(ErrorKind::Gradient, true)));
    assert!(!accepted(
        scenario,
        &WorkerOutcome::Outputs(outputs.clone())
    ));
}

#[test]
fn a_refusal_of_the_wrong_kind_or_atomicity_or_a_gradient_for_a_detached_result_is_rejected() {
    for (name, kind) in [
        ("f32_i32_exact_clean", ErrorKind::Gradient),
        ("f32_u8_exact_negative", ErrorKind::Execution),
    ] {
        let scenario = scenario_named(name);
        assert_eq!(scenario.expected(), &Expected::Refused(kind));
        assert!(accepted(scenario, &library(scenario)));
        assert!(accepted(scenario, &failure(kind, true)));

        let other = if kind == ErrorKind::Gradient {
            ErrorKind::Execution
        } else {
            ErrorKind::Gradient
        };
        assert!(!accepted(scenario, &failure(other, true)), "{name} kind");
        assert!(!accepted(scenario, &failure(kind, false)), "{name} atomic");
        assert!(!accepted(scenario, &failure(ErrorKind::Shape, true)));

        let wire = WorkerOutcome::Failure {
            kind: ValidationErrorKind::Setup,
            message: String::new(),
            operation_kind: Some(kind),
            mutation_atomic: true,
        };
        assert!(
            !accepted(scenario, &wire),
            "{name} not an operation failure"
        );

        let gradient = WorkerOutcome::Checked {
            outputs: vec![EncodedTensor::new(vec![3], vec![0; 12])],
            grads: vec![GradSlot::Defined(EncodedTensor::new(vec![3], vec![0; 12]))],
            paths: Vec::new(),
        };
        assert!(
            !accepted(scenario, &gradient),
            "{name} gradient for a detached result"
        );
    }
}

#[test]
fn a_planted_oracle_fault_disagrees_with_the_library() {
    // Truncating instead of rounding an F64 cotangent, keeping the imaginary part of a complex
    // one, and decoding a half as its bit pattern each give lanes the library does not return.
    let scenario = scenario_named("f32_f64_exact_specials");
    let library_grad = gradient_of(&library(scenario)).bytes().to_vec();
    let Seed::F64(values) = scenario_seed(scenario) else {
        panic!("an F64 seed")
    };

    let truncated: Vec<u8> = values
        .iter()
        .flat_map(|&value| {
            let rounded = value as f32;
            let toward_zero = if f64::from(rounded).abs() > value.abs() && rounded.is_finite() {
                if rounded > 0.0 {
                    rounded.next_down()
                } else {
                    rounded.next_up()
                }
            } else {
                rounded
            };
            toward_zero.to_le_bytes()
        })
        .collect();

    assert_ne!(truncated, library_grad);

    let scenario = scenario_named("f32_c128_exact_specials");
    let Seed::C128(pairs) = scenario_seed(scenario) else {
        panic!("a C128 seed")
    };

    let imaginary: Vec<u8> = pairs
        .iter()
        .flat_map(|&[_, imaginary]| (imaginary as f32).to_le_bytes())
        .collect();

    assert_ne!(imaginary, gradient_of(&library(scenario)).bytes());
}

fn scenario_seed(scenario: &CastGradientScenario) -> Seed {
    scenario.seed.clone().expect("a differentiable scenario")
}
