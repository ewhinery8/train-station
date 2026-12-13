//! Native complex parity, imaginary cotangents and the scalar/vector sub-negation conflict.
#![allow(clippy::print_stdout)]

use train_station::{BackwardOptions, C64, C128, Tensor};

use super::super::{CheckStatus, EncodedTensor, GradSlot, dtype_complex, gradients, judge};
use crate::worker::{CandidateCall, CandidateRegistry, CaseRequest, ProtocolLimits, RunKind};

fn native(request: &CaseRequest) -> crate::correctness::execute::helpers::SplitOutcome {
    super::super::split_outcome(
        crate::worker::probe_native_case(request, ProtocolLimits::DEFAULT).unwrap(),
    )
    .unwrap()
}

fn encode_tensor(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        crate::worker::process::encode_tensor_bytes(tensor).unwrap(),
    )
}

fn unary_axis_fixture(narrow: bool, imaginary_axis: bool) -> (crate::Fixture, Tensor) {
    let points = [0.25, 0.5, 0.75].map(|coordinate| {
        if imaginary_axis {
            (0.0, coordinate)
        } else {
            (coordinate, 0.0)
        }
    });
    let seeds = [0.5, -0.75, 1.25];
    let (input, seed) = if narrow {
        (
            Tensor::from_iter(
                points.map(|(real, imaginary)| C64::new(real as f32, imaginary as f32)),
                &[3],
            ),
            Tensor::from_iter(seeds.map(|value| C64::new(0.0, value as f32)), &[3]),
        )
    } else {
        (
            Tensor::from_iter(
                points.map(|(real, imaginary)| C128::new(real, imaginary)),
                &[3],
            ),
            Tensor::from_iter(seeds.map(|value| C128::new(0.0, value)), &[3]),
        )
    };

    let input = input.unwrap();
    let width = if narrow { 8 } else { 16 };

    let fixture = crate::Fixture::new(
        vec![crate::StorageBase::typed(
            "input",
            if narrow { "c64" } else { "c128" },
            (vec![3], encode_tensor(&input).bytes().to_vec()),
        )],
        vec![crate::FixtureTensor::new(
            "input",
            crate::TensorLayout {
                shape: vec![3],
                byte_strides: vec![width],
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: "input".into(),
                leaf_id: Some("input".into()),
                view_recipe: crate::ViewRecipe::Identity,
            },
        )],
    );

    (fixture, seed.unwrap())
}

#[test]
fn complex_unary_b_native_forward_and_imaginary_seeded_vjps_match_both_widths() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut observations = 0;
    for family in [
        "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
        "atanh", "sigmoid",
    ] {
        for narrow in [true, false] {
            for imaginary_axis in [false, true] {
                let (fixture, seed) = unary_axis_fixture(narrow, imaginary_axis);

                let request = CaseRequest::new(
                    "unary-b-imaginary-seed",
                    (family, "1.0.0"),
                    (vec![], fixture.encode().unwrap()),
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(encode_tensor(&seed));

                let reference = native(&request);
                assert_eq!(reference.outputs.len(), 1);
                let [GradSlot::Defined(reference_gradient)] = reference.grads.as_slice() else {
                    panic!("{family}/{narrow}/{imaginary_axis}: missing native gradient")
                };

                let scenario = dtype_complex::Scenario {
                    name: format!("{family}/{narrow}/{imaginary_axis}"),
                    fixture,
                    output: reference.outputs[0].clone(),
                    gradients: vec![reference_gradient.clone()],
                    seed: encode_tensor(&seed),
                    attributes: vec![],
                    narrow,
                };

                let imported = scenario
                    .fixture
                    .import_tracked(ProtocolLimits::DEFAULT)
                    .unwrap();

                let outputs = registry
                    .invoke(CandidateCall {
                        name: family,
                        version: "1.0.0",
                        attributes: &scenario.attributes,
                        inputs: &imported.inputs,
                    })
                    .unwrap();

                assert_eq!(outputs.len(), 1);
                assert_eq!(
                    outputs[0].dtype().identity(),
                    imported.inputs[0].dtype().identity()
                );

                let actual_output = encode_tensor(&outputs[0]);
                outputs[0]
                    .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                    .unwrap();
                let gradient = imported.leaves[0].as_ref().unwrap().grad().unwrap();
                assert_eq!(
                    gradient.dtype().identity(),
                    imported.inputs[0].dtype().identity()
                );
                let actual_gradient = encode_tensor(&gradient);

                for (order, actual, expected) in [
                    (0, &actual_output, &scenario.output),
                    (1, &actual_gradient, &scenario.gradients[0]),
                ] {
                    assert_eq!(
                        dtype_complex::judge_math(
                            dtype_complex::math_rule(family, order, &scenario, true),
                            actual,
                            expected,
                            narrow,
                        ),
                        (CheckStatus::Pass, None),
                        "{} order={order}",
                        scenario.name,
                    );
                }
                observations += 1;
            }
        }
    }

    assert_eq!(observations, 52);
}

#[test]
fn complex_matmul_panel_crossings_match_native_forward_and_nonuniform_seeded_vjp() {
    let mut observations = 0;
    for scenario in dtype_complex::scenarios("matmul")
        .into_iter()
        .filter(|scenario| {
            ["_8", "_9", "_10", "_11", "_12"]
                .iter()
                .any(|suffix| scenario.name.ends_with(suffix))
        })
    {
        let request = CaseRequest::new(
            &scenario.name,
            ("matmul", "1.0.0"),
            (
                scenario.attributes.clone(),
                scenario.fixture.encode().unwrap(),
            ),
        )
        .with_run_kind(RunKind::Vjp)
        .with_seed(scenario.seed.clone());
        let actual = native(&request);

        assert_eq!(
            judge(
                &actual.outputs,
                std::slice::from_ref(&scenario.output),
                scenario.narrow
            ),
            (CheckStatus::Pass, None),
            "{} output",
            scenario.name,
        );

        let expected: Vec<_> = scenario
            .gradients
            .iter()
            .cloned()
            .map(GradSlot::Defined)
            .collect();
        assert_eq!(
            gradients(&actual.grads, &expected, scenario.narrow),
            (CheckStatus::Pass, None),
            "{} gradients",
            scenario.name,
        );
        observations += 1;
    }

    assert_eq!(observations, 10);
}

#[test]
fn complex_alpha_native_forward_and_seeded_vjp_match_independent_edges() {
    let mut observations = 0;
    let mut exceptions = 0;
    for family in ["add", "sub"] {
        for scenario in dtype_complex::scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.contains("_edge_"))
        {
            for order in [0, 1] {
                let mut request = CaseRequest::new(
                    &scenario.name,
                    (family, "1.0.0"),
                    (
                        scenario.attributes.clone(),
                        scenario.fixture.encode().unwrap(),
                    ),
                );

                if order == 1 {
                    request = request
                        .with_run_kind(RunKind::Vjp)
                        .with_seed(scenario.seed.clone());
                }

                let actual = native(&request);

                assert_eq!(
                    judge(
                        &actual.outputs,
                        std::slice::from_ref(&scenario.output),
                        scenario.narrow
                    ),
                    (CheckStatus::Pass, None),
                    "{family}/{} order={order} output",
                    scenario.name
                );

                let mut verdict = "native parity";
                if order == 1 {
                    let mut expected: Vec<_> = scenario
                        .gradients
                        .iter()
                        .cloned()
                        .map(GradSlot::Defined)
                        .collect();

                    if family == "sub"
                        && (scenario.name.ends_with("edge_lanes")
                            || scenario.name.ends_with("edge_first_lanes"))
                    {
                        assert_eq!(
                            gradients(&actual.grads, &expected, scenario.narrow).0,
                            CheckStatus::Fail
                        );

                        // These fixtures have 81 elements: the first 80 meet native vector negation;
                        // the last one meets scalar sign-negation. Real alpha=1 is skipped.
                        let mut bytes = scenario.gradients[1].bytes().to_vec();
                        let width = if scenario.narrow { 4 } else { 8 };
                        for component in bytes[..80 * 2 * width].chunks_exact_mut(width) {
                            if scenario.narrow {
                                let value = f32::from_le_bytes(component.try_into().unwrap());
                                if value == 0.0 {
                                    component.copy_from_slice(&0.0f32.to_le_bytes());
                                }
                            } else {
                                let value = f64::from_le_bytes(component.try_into().unwrap());
                                if value == 0.0 {
                                    component.copy_from_slice(&0.0f64.to_le_bytes());
                                }
                            }
                        }

                        expected[1] = GradSlot::Defined(EncodedTensor::new(vec![81], bytes));
                        exceptions += 1;
                        verdict = "independent sign-negation; native vector zero-minus conflict";
                    }

                    assert_eq!(
                        gradients(&actual.grads, &expected, scenario.narrow),
                        (CheckStatus::Pass, None),
                        "{family}/{} native gradient",
                        scenario.name
                    );
                }

                println!("{family}/{} order={order}: {verdict}", scenario.name);
                observations += 1;
            }
        }
    }

    assert_eq!((observations, exceptions), (80, 4));
}

#[test]
fn complex_sub_native_zero_seed_changes_sign_between_vector_body_and_scalar_tail() {
    for narrow in [true, false] {
        let width = if narrow { 8 } else { 16 };
        for count in [1, 81] {
            let scalar = if narrow {
                [0.0f32, -0.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
            } else {
                [0.0f64, -0.0]
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect::<Vec<_>>()
            };

            let mut bases = Vec::new();
            let mut tensors = Vec::new();
            for name in ["left", "right"] {
                bases.push(crate::StorageBase::typed(
                    name,
                    if narrow { "c64" } else { "c128" },
                    (vec![count], vec![0; count * width]),
                ));
                tensors.push(crate::FixtureTensor::new(
                    name,
                    crate::TensorLayout {
                        shape: vec![count],
                        byte_strides: vec![width as isize],
                        byte_offset: 0,
                    },
                    crate::TensorIdentity {
                        base_id: name.into(),
                        leaf_id: Some(name.into()),
                        view_recipe: crate::ViewRecipe::Identity,
                    },
                ));
            }

            let request = CaseRequest::new(
                "sub-zero-position",
                ("sub", "1.0.0"),
                (
                    vec![],
                    crate::Fixture::new(bases, tensors).encode().unwrap(),
                ),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(vec![count as u64], scalar.repeat(count)));

            let actual = native(&request);
            let GradSlot::Defined(right) = &actual.grads[1] else {
                panic!("missing right gradient")
            };

            let mut expected = scalar.clone();
            expected[width / 2 - 1] ^= 0x80;
            expected[width - 1] ^= 0x80;
            let expected_scalar = expected.clone();
            if count == 81 {
                expected = vec![0; width * 80];
                expected.extend_from_slice(&expected_scalar);
            }

            assert_eq!(right.bytes(), expected);

            println!(
                "sub {} count={count} seed=(+0,-0): first={:?} last={:?}",
                if narrow { "c64" } else { "c128" },
                &right.bytes()[..width],
                &right.bytes()[(count - 1) * width..]
            );
        }
    }
}
