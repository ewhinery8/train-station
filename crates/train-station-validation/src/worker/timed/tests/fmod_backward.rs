//! The tracked forward and backward clock of the detached `fmod` literal rows: exact intake,
//! requested gradients on the candidate, the matched native retirement, and the refusals around it.

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::worker::timed::tests::fmod::{request, typed};
use crate::worker::timed::tests::test_support::comparison_request;
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

/// Dividends `7.5` and `9.5` over the single divisor `2` truncate to the quotients `3` and `4`: the
/// dividend gradient is the ones seed and the divisor gradient sums `-3 - 4`.
fn fixture(dtype: &str, width: usize) -> Fixture {
    typed((dtype, width), &[7.5, 9.5], 2.0)
}

fn backward(request: &CaseRequest, scope: TimingScope, tracking: u8) -> CaseRequest {
    let ticket = request.timing().unwrap();
    let timing = TimingTicket::new(scope, ticket.iterations(), ticket.workers())
        .with_tracking(tracking)
        .with_shape(
            (ticket.rank_a(), ticket.dims_a()),
            (ticket.rank_b(), ticket.dims_b()),
        );

    request.clone().with_timing(timing)
}

fn tracked(request: &CaseRequest, tracking: u8) -> CaseRequest {
    backward(request, TimingScope::ForwardBackward, tracking)
}

/// The output followed by every requested gradient of one candidate iteration.
fn iteration_bytes(request: &CaseRequest) -> Result<Vec<EncodedTensor>, crate::ValidationError> {
    let registry = CandidateRegistry::seed().unwrap();
    let ticket = request.timing().unwrap();
    let literal = literal_binary_fixture(request, ticket)?.unwrap();
    let runtime = super::super::runtime_for(ticket.workers())?;

    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request,
            runtime: &runtime,
            operands: &[],
            literal: Some(&literal),
        };

        let mut hold = super::super::setup_hold(call, ticket)?;
        let iteration = super::super::work(call, ticket, (&mut hold, None))?;

        iteration
            .tensors
            .iter()
            .map(|tensor| {
                Ok(EncodedTensor::new(
                    tensor.shape().iter().map(|&axis| axis as u64).collect(),
                    crate::worker::process::encode_tensor_bytes(tensor)?,
                ))
            })
            .collect()
    })
}

fn floats(dtype: &str, values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            "f32" => (value as f32).to_le_bytes().to_vec(),
            "f16" => train_station::F16::from_f64(value).0.to_le_bytes().to_vec(),
            "bf16" => train_station::Bf16::from_f64(value)
                .0
                .to_le_bytes()
                .to_vec(),
            _ => value.to_le_bytes().to_vec(),
        })
        .collect()
}

#[test]
fn fmod_literal_backward_publishes_the_requested_gradients_on_the_candidate() {
    for (dtype, width) in [("f32", 4), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        let base = request(&fixture(dtype, width));
        for (tracking, gradients) in [
            (1u8, vec![vec![1.0, 1.0]]),
            (2, vec![vec![-7.0]]),
            (3, vec![vec![1.0, 1.0], vec![-7.0]]),
        ] {
            let outputs = iteration_bytes(&tracked(&base, tracking)).unwrap();
            assert_eq!(outputs[0].bytes(), floats(dtype, &[1.5, 1.5]), "{dtype}");
            assert_eq!(outputs.len(), 1 + gradients.len(), "{dtype} {tracking}");
            for (output, expected) in outputs[1..].iter().zip(&gradients) {
                assert_eq!(
                    output.bytes(),
                    floats(dtype, expected),
                    "{dtype} {tracking}"
                );
                assert_eq!(
                    output.shape(),
                    [expected.len() as u64],
                    "{dtype} {tracking}"
                );
            }
        }
    }
}

#[test]
fn fmod_literal_backward_clock_counts_output_and_gradient_bytes() {
    let registry = CandidateRegistry::seed().unwrap();
    for (dtype, width) in [("f32", 4u64), ("f64", 8)] {
        let base = request(&fixture(dtype, width as usize));
        // Output of two elements, dividend gradient of two, divisor gradient of one.
        for (tracking, elements) in [(1u8, 4u64), (2, 3), (3, 5)] {
            let request = tracked(&base, tracking);
            let WorkerOutcome::Timed { facts, .. } =
                super::super::execute(&registry, &request).unwrap()
            else {
                panic!("timed backward");
            };
            assert_eq!(facts.output_bytes(), elements * width, "{dtype} {tracking}");
            assert!(facts.fence_observed() && !facts.work_skipped());
            assert!(!facts.reused_ready() && !facts.materialized_inside());
        }
    }
}

#[test]
fn fmod_literal_backward_receipts_reject_missing_work_fence_and_reused_ready() {
    let request = tracked(&request(&fixture("f32", 4)), 3);
    let registry = CandidateRegistry::seed().unwrap();

    for mutant in [
        TimingMutant::SkipWork,
        TimingMutant::OmitFence,
        TimingMutant::ReuseReady,
    ] {
        let request = request
            .clone()
            .with_timing(request.timing().unwrap().with_mutant(mutant));

        let WorkerOutcome::Timed { facts, .. } =
            super::super::execute(&registry, &request).unwrap()
        else {
            panic!("timed fault");
        };

        let verdict = crate::benchmark::judge(crate::benchmark::Gate {
            skipped: facts.work_skipped(),
            reused_ready: facts.reused_ready(),
            fence_omitted: !facts.fence_observed(),
            materialized_inside: facts.materialized_inside(),
            ..crate::benchmark::Gate::clear()
        });
        assert!(
            !verdict.speed_eligible && !verdict.oracle_eligible,
            "{mutant:?}"
        );
    }
}

/// Half rows reach the intake with exact typed bytes and the candidate serves the half result and
/// each requested gradient in its operand's half dtype: the dividend gradient is the ones
/// seed and the divisor gradient sums `-(3 + 4)` in the half.
#[test]
fn half_fmod_backward_literals_pass_the_intake_and_the_candidate_serves_them() {
    for dtype in ["f16", "bf16"] {
        let request = tracked(&request(&fixture(dtype, 2)), 3);
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap())
                .unwrap()
                .is_some(),
            "{dtype}"
        );

        let outputs = iteration_bytes(&request).unwrap();
        assert_eq!(outputs.len(), 3, "{dtype}");
        assert_eq!(outputs[0].bytes(), floats(dtype, &[1.5, 1.5]), "{dtype}");
        assert_eq!(outputs[1].bytes(), floats(dtype, &[1.0, 1.0]), "{dtype}");
        assert_eq!(outputs[2].bytes(), floats(dtype, &[-7.0]), "{dtype}");

        let registry = CandidateRegistry::seed().unwrap();
        assert!(
            super::super::execute(&registry, &request).is_ok(),
            "{dtype}"
        );
    }
}

#[test]
fn fmod_literal_backward_rejects_wrong_clocks_seeds_and_operations() {
    let base = request(&fixture("f32", 4));
    let valid = tracked(&base, 3);
    let ticket = valid.timing().unwrap();

    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        valid.clone().with_force_path("fmod_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(ticket.with_owners(2)),
        tracked(&base, 0),
        tracked(&base, 4),
        tracked(&base, 7),
        CaseRequest::new(
            "version",
            ("fmod", "2.0.0"),
            (vec![], fixture("f32", 4).encode().unwrap()),
        )
        .with_timing(ticket),
        CaseRequest::new(
            "attrs",
            ("fmod", "1.0.0"),
            (vec![1], fixture("f32", 4).encode().unwrap()),
        )
        .with_timing(ticket),
    ];

    for pattern in [
        TimingPattern::Transposed,
        TimingPattern::PowVaried,
        TimingPattern::FmodVaried,
    ] {
        bad.push(valid.clone().with_timing(ticket.with_pattern(pattern)));
    }

    for scope in [
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        for tracking in [0u8, 1, 3] {
            bad.push(backward(&base, scope, tracking));
        }
    }
    // Comparisons have no backward literal clock.

    let operand = fixture("f32", 4);
    for operation in ["eq", "ge"] {
        bad.push(tracked(&comparison_request(operation, &operand), 3));
    }

    let registry = CandidateRegistry::seed().unwrap();
    for request in bad {
        let ticket = request.timing().unwrap();
        assert!(
            literal_binary_fixture(&request, ticket).is_err(),
            "{} {:?} {}",
            request.case_id(),
            ticket.scope(),
            ticket.tracking()
        );
        assert!(super::super::execute(&registry, &request).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&request).is_err());
    }

    // `fmod_int` shares the recipe but is not a literal row.
    let integer = tracked(&comparison_request("fmod_int", &operand), 3);
    assert!(
        literal_binary_fixture(&integer, integer.timing().unwrap())
            .unwrap()
            .is_none()
    );
}

#[test]
fn generated_fmod_backward_requests_keep_their_frozen_path() {
    for operation in ["fmod", "fmod_int"] {
        for pattern in [TimingPattern::FmodVaried, TimingPattern::PowVaried] {
            let generated = CaseRequest::new("generated", (operation, "1.0.0"), (vec![], vec![]))
                .with_timing(
                    TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
                        .with_tracking(3)
                        .with_pattern(pattern)
                        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1])),
                );
            assert!(
                literal_binary_fixture(&generated, generated.timing().unwrap())
                    .unwrap()
                    .is_none(),
                "{operation} {pattern:?}"
            );
        }
    }
}

/// A logical `[2, 2]` transposed view over a column-major `[2, 2]` base beside a plain operand.
pub(in super::super) fn transposed_fixture() -> Fixture {
    let operand = |id: &str, view: bool| {
        let (strides, view_recipe) = if view {
            (vec![4, 8], ViewRecipe::Transpose { dim0: 0, dim1: 1 })
        } else {
            (vec![8, 4], ViewRecipe::Identity)
        };
        let base = StorageBase::typed(
            id,
            "f32",
            (vec![2, 2], floats("f32", &[5.5, 6.5, 7.5, 8.5])),
        );
        let tensor = FixtureTensor::new(
            id,
            TensorLayout {
                shape: vec![2, 2],
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.into(),
                leaf_id: None,
                view_recipe,
            },
        );

        (base, tensor)
    };
    let ((left, left_tensor), (right, right_tensor)) =
        (operand("left", true), operand("right", false));

    Fixture::new(vec![left, right], vec![left_tensor, right_tensor])
}

/// A view keeps its forward clock, but its leaf gradient has the storage's shape, which the matched
/// gradient bytes do not describe, so the backward clock is plain operands only.
#[test]
fn fmod_literal_backward_refuses_view_operands_while_the_forward_clock_accepts_them() {
    let forward = request(&transposed_fixture());
    assert!(
        literal_binary_fixture(&forward, forward.timing().unwrap())
            .unwrap()
            .is_some()
    );

    for tracking in 1..=3 {
        let backward = tracked(&forward, tracking);
        assert!(
            literal_binary_fixture(&backward, backward.timing().unwrap()).is_err(),
            "{tracking}"
        );

        let registry = CandidateRegistry::seed().unwrap();
        assert!(
            super::super::execute(&registry, &backward).is_err(),
            "{tracking}"
        );
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&backward).is_err());
    }
    // The same operands made plain are accepted, so the refusal is the view, not the shape.

    let plain = request(&typed(("f32", 4), &[7.5, 9.5], 2.0));
    let backward = tracked(&plain, 3);
    assert!(
        literal_binary_fixture(&backward, backward.timing().unwrap())
            .unwrap()
            .is_some()
    );
}

#[cfg(feature = "libtorch-reference")]
mod native {
    use std::{mem::size_of, ptr};

    use super::{backward, fixture, request, tracked};
    use crate::fixture::FixtureDtype;
    use crate::worker::ffi::{
        ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
        NativeResult, PART_METADATA, PART_VALUES, RunDescriptor,
    };
    use crate::worker::native::owned_literal_inputs;
    use crate::worker::{RecipeId, TimingMutant, TimingScope, TimingTicket, WorkerOutcome};

    /// The native clock times the same completed work as the candidate for every dtype, tracking
    /// subset and worker count: the output plus the requested gradients in the operand dtype.
    #[test]
    fn native_literal_backward_retires_output_and_gradients_inside_the_clock() {
        for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
            for (tracking, elements) in [(1u8, 4u64), (2, 3), (3, 5)] {
                for workers in [1, 4] {
                    let base = request(&fixture(dtype, width as usize));
                    let timing = TimingTicket::new(TimingScope::ForwardBackward, 3, workers)
                        .with_warmup(1)
                        .with_tracking(tracking)
                        .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]));
                    let request = base.with_timing(timing);

                    let WorkerOutcome::Timed { facts, .. } =
                        crate::worker::probe_native_timed(&request).unwrap()
                    else {
                        panic!("native backward {dtype}");
                    };

                    let label = format!("{dtype} {tracking} {workers}");
                    assert_eq!(facts.output_bytes(), elements * width, "{label}");
                    assert!(facts.fence_observed(), "{label}");

                    let faulty = request.with_timing(timing.with_mutant(TimingMutant::SkipWork));
                    assert!(
                        crate::worker::probe_native_timed(&faulty).is_err(),
                        "{label}"
                    );
                }
            }
        }
    }

    /// The scopes without a literal form stay refused natively, as does an untracked backward.
    #[test]
    fn native_literal_backward_refuses_clocks_without_a_literal_form() {
        let base = request(&fixture("f16", 2));

        for scope in [
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            assert!(
                crate::worker::probe_native_timed(&backward(&base, scope, 3)).is_err(),
                "{scope:?}"
            );
        }

        assert!(crate::worker::probe_native_timed(&tracked(&base, 0)).is_err());
    }

    fn export(result: &NativeResult, ordinal: u32) -> (&'static str, Vec<u8>) {
        let metadata = result
            .export(ExportQuery {
                ordinal,
                part: PART_METADATA,
            })
            .unwrap();
        let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
        let values = result
            .export(ExportQuery {
                ordinal,
                part: PART_VALUES,
            })
            .unwrap();

        (FixtureDtype::coded(code).unwrap().name, values)
    }

    /// The cotangent of a half result is a half ones tensor: with it the dividend gradient is the
    /// seed and the divisor gradient is `-sum(div_trunc)` in the operand dtype, at
    /// one and four workers.
    #[test]
    fn native_half_seed_of_ones_yields_the_oracle_gradients() {
        for dtype in ["f16", "bf16"] {
            let operands = fixture(dtype, 2);
            let seed =
                owned_literal_inputs(&super::super::fmod::typed((dtype, 2), &[1.0, 1.0], 1.0), 0)
                    .unwrap();
            let owned = owned_literal_inputs(&operands, 3).unwrap();
            let half = |values: &[f64]| -> Vec<u8> {
                values
                    .iter()
                    .flat_map(|&value| {
                        if dtype == "f16" {
                            train_station::F16::from_f64(value).0.to_le_bytes()
                        } else {
                            train_station::Bf16::from_f64(value).0.to_le_bytes()
                        }
                    })
                    .collect()
            };

            for workers in [1, 4] {
                let context =
                    NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();

                let case = context
                    .prepare(&CaseDescriptor {
                        abi_version: ABI_VERSION,
                        struct_size: size_of::<CaseDescriptor>() as u32,
                        recipe_id: RecipeId::Fmod.as_u32(),
                        input_count: owned.descriptors.len() as u32,
                        inputs: owned.descriptors.as_ptr(),
                        attributes: ptr::null(),
                        attributes_bytes: 0,
                    })
                    .unwrap();

                let result = case
                    .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                    .unwrap();

                assert_eq!(export(&result, 0), (dtype, half(&[1.5, 1.5])), "{dtype}");
                assert_eq!(export(&result, 1), (dtype, half(&[1.0, 1.0])), "{dtype}");
                assert_eq!(export(&result, 2), (dtype, half(&[-7.0])), "{dtype}");
            }
        }
    }
}
