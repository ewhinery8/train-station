//! Native position counterexamples for the three multiplication exceptions.
#![allow(clippy::print_stdout)]

use super::super::{CheckStatus, EncodedTensor, GradSlot, dtype_complex, gradients, judge};
use crate::worker::{CaseRequest, ProtocolLimits, RunKind};

fn native(request: &CaseRequest) -> crate::correctness::execute::helpers::SplitOutcome {
    super::super::split_outcome(
        crate::worker::probe_native_case(request, ProtocolLimits::DEFAULT).unwrap(),
    )
    .unwrap()
}

fn components(tensor: &EncodedTensor, narrow: bool) -> Vec<f64> {
    if narrow {
        tensor
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f64::from(f32::from_le_bytes(*bytes)))
            .collect()
    } else {
        tensor
            .bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| f64::from_le_bytes(*bytes))
            .collect()
    }
}

fn encode(values: &[f64], shape: &[u64], narrow: bool) -> EncodedTensor {
    let bytes = if narrow {
        values
            .iter()
            .flat_map(|&value| (value as f32).to_le_bytes())
            .collect()
    } else {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    EncodedTensor::new(shape.to_vec(), bytes)
}

// Exact native dispositions, rather than accepting an arbitrary mismatch with the independent
// oracle. All unchanged coordinates must still match, including zero signs and nonfinite classes.
fn native_exception_output(scenario: &dtype_complex::Scenario) -> EncodedTensor {
    let mut expected = components(&scenario.output, scenario.narrow);
    if scenario.name.ends_with("c64_edge_overflow_scaling") {
        for (index, value) in [
            (0, f64::INFINITY),
            (2, f64::NEG_INFINITY),
            (7, f64::NEG_INFINITY),
            (9, f64::INFINITY),
        ] {
            expected[index] = value;
        }
    } else if scenario.name.ends_with("c128_edge_overflow_scaling") {
        expected[9] = f64::INFINITY;
    } else {
        assert!(scenario.name.ends_with("c128_edge_subnormal"));
        expected[96] = -0.0;
    }

    encode(&expected, scenario.output.shape(), scenario.narrow)
}

#[test]
fn mul_native_edges_and_seeded_vjps_have_exact_exception_scope() {
    let mut observations = 0;
    let mut exceptions = 0;
    for scenario in dtype_complex::scenarios("mul")
        .into_iter()
        .filter(|scenario| scenario.name.contains("_edge_"))
    {
        for order in [0, 1] {
            let mut request = CaseRequest::new(
                &scenario.name,
                ("mul", "1.0.0"),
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
            let exception = scenario.name.ends_with("edge_overflow_scaling")
                || scenario.name.ends_with("c128_edge_subnormal");
            let expected_status = if exception {
                CheckStatus::Fail
            } else {
                CheckStatus::Pass
            };

            assert_eq!(
                judge(
                    &actual.outputs,
                    std::slice::from_ref(&scenario.output),
                    scenario.narrow
                )
                .0,
                expected_status,
                "{} order={order}",
                scenario.name
            );

            if exception {
                println!(
                    "{} order={order} native={:?} independent={:?}",
                    scenario.name,
                    components(&actual.outputs[0], scenario.narrow),
                    components(&scenario.output, scenario.narrow)
                );
                if order == 0 {
                    exceptions += 1;
                }

                assert_eq!(
                    judge(
                        &actual.outputs,
                        &[native_exception_output(&scenario)],
                        scenario.narrow
                    ),
                    (CheckStatus::Pass, None),
                    "{} exact native output",
                    scenario.name
                );
            }

            if order == 1 {
                let expected: Vec<_> = scenario
                    .gradients
                    .iter()
                    .cloned()
                    .map(GradSlot::Defined)
                    .collect();
                assert_eq!(
                    gradients(&actual.grads, &expected, scenario.narrow),
                    (CheckStatus::Pass, None),
                    "{} gradient",
                    scenario.name
                );
            }

            observations += 1;
        }
    }

    assert_eq!((observations, exceptions), (40, 3));
}

fn position_request(narrow: bool, count: usize, pair: [(f64, f64); 2]) -> CaseRequest {
    let width = if narrow { 8 } else { 16 };
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (name, value) in ["left", "right"].into_iter().zip(pair) {
        let bytes: Vec<_> = if narrow {
            [value.0 as f32, value.1 as f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        } else {
            [value.0, value.1]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect()
        };

        bases.push(crate::StorageBase::typed(
            name,
            if narrow { "c64" } else { "c128" },
            (vec![count], bytes.repeat(count)),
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

    CaseRequest::new(
        "mul-position",
        ("mul", "1.0.0"),
        (
            vec![],
            crate::Fixture::new(bases, tensors).encode().unwrap(),
        ),
    )
}

#[test]
fn mul_native_scalar_and_vector_positions_expose_overflow_and_zero_sign_conflicts() {
    let mut observations = 0;
    for narrow in [true, false] {
        let max = if narrow {
            f64::from(f32::MAX)
        } else {
            f64::MAX
        };
        let minimum = if narrow {
            f64::from(f32::MIN_POSITIVE)
        } else {
            f64::MIN_POSITIVE
        };
        for (pair, independent, contracted) in [
            (
                [(1.5, -2.0), (-max, max)],
                [f64::NAN, f64::INFINITY],
                [f64::INFINITY, f64::INFINITY],
            ),
            (
                [(max, max), (max, max)],
                [f64::NAN, f64::INFINITY],
                [f64::NEG_INFINITY, f64::INFINITY],
            ),
            (
                [(max, max), (1.0, 1.0)],
                [0.0, f64::INFINITY],
                [0.0, f64::INFINITY],
            ),
            (
                [(max, -max), (2.0, 2.0)],
                [f64::INFINITY, f64::NAN],
                [f64::INFINITY, f64::NEG_INFINITY],
            ),
            (
                [(-max, max), (max, max)],
                [f64::NEG_INFINITY, f64::NAN],
                [f64::NEG_INFINITY, f64::INFINITY],
            ),
            (
                [(max, 0.0), (max, max)],
                [f64::INFINITY, f64::INFINITY],
                [f64::INFINITY, f64::INFINITY],
            ),
            (
                [(-minimum, -minimum), (minimum, minimum)],
                [0.0, -0.0],
                [-0.0, -0.0],
            ),
        ] {
            for count in [1, 6, 17] {
                let actual = native(&position_request(narrow, count, pair));
                let values = components(&actual.outputs[0], narrow);

                println!(
                    "narrow={narrow} count={count} pair={pair:?} first={:?} last={:?}",
                    &values[..2],
                    &values[(count - 1) * 2..]
                );

                // The installed C64 scalar cleanup contracts groups at length six, but not
                // length one. C128's vector prefix is unfused; its scalar cleanup contracts.
                let expected: Vec<_> = (0..count)
                    .flat_map(|index| {
                        let is_contracted = if narrow {
                            count == 6
                        } else {
                            index >= count / 4 * 4
                        };
                        if is_contracted {
                            contracted
                        } else {
                            independent
                        }
                    })
                    .collect();

                assert_eq!(
                    judge(
                        &actual.outputs,
                        &[encode(&expected, &[count as u64], narrow)],
                        narrow
                    ),
                    (CheckStatus::Pass, None),
                    "native narrow={narrow} count={count} pair={pair:?}"
                );
                observations += 1;
            }
        }
    }

    assert_eq!(observations, 42);
}
