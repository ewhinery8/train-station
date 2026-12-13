use super::super::{Call, execute, finish, materialize, operands_from, setup_hold, work};
use crate::worker::{
    CandidateRegistry, CaseRequest, TimingPattern, TimingScope, TimingTicket, WorkerOutcome,
};

#[test]
fn value_pattern_leaves_match_literal_bits_before_the_clock() {
    use TimingPattern::{
        FmodHuge, FmodMixed8, FmodMixed128, FmodSpecial, FmodSubnormal, FmodVaried, PowInteger,
        PowRange, PowSpecial, PowVaried,
    };
    let registry = CandidateRegistry::seed().unwrap();
    let probes = [
        (PowVaried, "pow", 0, [0x3e00_0000, 0xc010_0000]),
        (PowVaried, "pow", 7, [0x4080_0000, 0x4070_0000]),
        (PowInteger, "pow", 0, [0xc040_0000, 0xc040_0000]),
        (PowInteger, "pow", 7, [0x40a0_0000, 0x4080_0000]),
        (PowRange, "pow", 0, [1, 0x3f00_0000]),
        (PowRange, "pow", 8, [0x3f80_0001, 0x4b00_0000]),
        (PowRange, "pow", 9, [0x3f7f_ffff, 0xcb00_0000]),
        (PowRange, "pow", 10, [0x4f80_0000, 0xc080_0000]),
        (PowSpecial, "pow", 0, [0x8000_0000, 0xc040_0000]),
        (PowSpecial, "pow", 3, [0x3f80_0000, 0xffc0_5678]),
        (PowSpecial, "pow", 6, [0x7fc0_0123, 0]),
        (FmodVaried, "fmod", 0, [0xc1fe_0000, 0x3e99_999a]),
        (FmodVaried, "fmod", 3, [0x8000_0000, 0xc0a0_0000]),
        (FmodHuge, "fmod", 0, [0x7f7f_ffff, 1]),
        (FmodHuge, "fmod", 1, [0xff7f_ffff, 0x8000_0001]),
        (FmodMixed8, "fmod", 6, [0x40a8_0000, 0xc000_0000]),
        (FmodMixed8, "fmod", 7, [0xff7f_ffff, 0x8000_0001]),
        (FmodMixed128, "fmod", 120, [0xc1fe_0000, 0x3e99_999a]),
        (FmodMixed128, "fmod", 127, [0xff7f_ffff, 0x8000_0001]),
        (FmodSubnormal, "fmod", 7, [0x8000_003f, 0x8000_000b]),
        (FmodSpecial, "fmod", 0, [0x7fc0_0123, 0x4040_0000]),
        (FmodSpecial, "fmod", 1, [0x3f80_0000, 0xffc0_5678]),
    ];

    for (pattern, operation, index, expected) in probes {
        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
            .with_pattern(pattern)
            .with_shape((1, [129, 1, 1]), (1, [129, 1, 1]));
        let request = CaseRequest::new("values", (operation, "1.0.0"), (Vec::new(), Vec::new()))
            .with_timing(ticket);
        let operands = operands_from(&registry, &request, ticket).unwrap();
        let inputs = materialize(&operands).unwrap();
        for operand in 0..2 {
            assert_eq!(operands[operand].values[index].to_bits(), expected[operand]);
            assert_eq!(
                inputs[operand].to_vec::<f32>().unwrap()[index].to_bits(),
                expected[operand]
            );
            assert_eq!(
                pattern
                    .input_value(operand, index + pattern.input_period())
                    .to_bits(),
                expected[operand]
            );
        }
    }

    let scalar = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_pattern(PowVaried)
        .with_shape((1, [9, 1, 1]), (0, [1, 1, 1]));
    let request = CaseRequest::new(
        "scalar",
        ("pow_scalar", "1.0.0"),
        (2.5f32.to_le_bytes().to_vec(), Vec::new()),
    )
    .with_timing(scalar);
    assert_eq!(operands_from(&registry, &request, scalar).unwrap().len(), 1);

    let invalid =
        CaseRequest::new("invalid", ("add", "1.0.0"), (Vec::new(), Vec::new())).with_timing(scalar);
    assert!(operands_from(&registry, &invalid, scalar).is_err());
}

#[test]
fn explicit_empty_timing_shape_does_not_materialize_one_element() {
    let registry = CandidateRegistry::seed().unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_shape((1, [0, 1, 1]), (1, [0, 1, 1]));
    let request =
        CaseRequest::new("empty", ("pow", "1.0.0"), (Vec::new(), Vec::new())).with_timing(ticket);
    let operands = operands_from(&registry, &request, ticket).unwrap();

    assert!(
        operands
            .iter()
            .all(|operand| operand.values.is_empty() && operand.shape == [0])
    );

    assert!(
        materialize(&operands)
            .unwrap()
            .iter()
            .all(|input| input.numel() == 0)
    );

    let WorkerOutcome::Timed { facts, .. } = execute(&registry, &request).unwrap() else {
        panic!("empty timing");
    };
    assert_eq!(facts.output_bytes(), 0);
}

fn finite_request(
    operation: &'static str,
    numel: u32,
) -> (CaseRequest, TimingTicket, Vec<Vec<f32>>) {
    let (pattern, left, right) = if operation == "fmod" {
        (
            TimingPattern::FmodVaried,
            [-31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75],
            [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3],
        )
    } else {
        (
            TimingPattern::PowVaried,
            [0.125, 0.25, 0.5, 0.75, 1.125, 1.5, 2.0, 4.0],
            [-2.25, -1.5, -0.75, 0.0, 0.5, 1.25, 2.5, 3.75],
        )
    };

    let scalar = operation == "pow_scalar";
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
        .with_shape((1, [numel, 1, 1]), (u8::from(!scalar), [numel, 1, 1]))
        .with_pattern(pattern);
    let attributes = if scalar {
        2.5f32.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };

    let request = CaseRequest::new(
        "finite-varied-fb",
        (operation, "1.0.0"),
        (attributes, Vec::new()),
    )
    .with_timing(ticket);

    let mut values = vec![(0..numel as usize).map(|index| left[index % 8]).collect()];
    if !scalar {
        values.push((0..numel as usize).map(|index| right[index % 8]).collect());
    }

    (request, ticket, values)
}

fn candidate_fb_values(
    request: &CaseRequest,
    ticket: TimingTicket,
    expected: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = super::super::runtime_for(1).unwrap();
    let operands = operands_from(&registry, request, ticket).unwrap();

    let call = Call {
        registry: &registry,
        request,
        runtime: &runtime,
        operands: &operands,
        literal: None,
    };

    runtime.enter(|| {
        let mut hold = setup_hold(call, ticket).unwrap();

        for (leaf, expected) in hold.prepared.iter().zip(expected) {
            assert_eq!(
                leaf.to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        assert_eq!(
            hold.seed
                .as_ref()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![0x3f80_0000; expected[0].len()]
        );

        let mut previous = Vec::new();
        let mut observed = super::super::BlockReceipt::new();
        for _ in 0..2 {
            let fenced = work(call, ticket, (&mut hold, None)).unwrap();
            let values = fenced
                .tensors
                .iter()
                .map(|tensor| tensor.to_vec::<f32>().unwrap())
                .collect::<Vec<_>>();
            assert_candidate_accuracy(request, expected, &values);
            if !previous.is_empty() {
                assert_eq!(values, previous);
            }
            previous = values;
            observed.include(
                finish(crate::worker::TimingMutant::None, fenced).unwrap(),
                super::super::RequiredWork::for_scope(ticket.scope()),
            );
        }

        assert_eq!(observed.flags(), crate::worker::timed_paths::FLAG_FENCE);
        previous
    })
}

fn assert_candidate_accuracy(request: &CaseRequest, inputs: &[Vec<f32>], results: &[Vec<f32>]) {
    use crate::correctness::oracle::{OracleStatus, score_forward, score_vjp};
    let shapes = inputs
        .iter()
        .map(|input| vec![input.len()])
        .collect::<Vec<_>>();

    let forward = score_forward(
        request.operation_name(),
        inputs,
        &shapes,
        request.attributes(),
        &results[0],
        None,
    );
    assert_eq!(forward.status(), OracleStatus::Pass, "{forward:?}");

    let grads = results[1..].iter().cloned().map(Some).collect::<Vec<_>>();

    let backward = score_vjp(
        request.operation_name(),
        inputs,
        &shapes,
        request.attributes(),
        &vec![1.0; results[0].len()],
        &grads,
        &vec![true; inputs.len()],
    );
    assert_eq!(backward.status(), OracleStatus::Pass, "{backward:?}");
}

#[test]
fn finite_varied_backward_prepares_literal_leaves_seed_and_fresh_candidate_gradients() {
    for operation in ["pow", "pow_scalar", "fmod"] {
        let (request, ticket, expected) = finite_request(operation, 9);
        let results = candidate_fb_values(&request, ticket, &expected);
        assert_eq!(results.len(), expected.len() + 1);
        assert!(results.iter().all(|values| values.len() == 9));
    }
}

#[cfg(feature = "libtorch-reference")]
fn semantic_native_result(result: &crate::worker::ffi::NativeResult, candidate: &[Vec<f32>]) {
    use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
    use crate::worker::EncodedTensor;
    use crate::worker::ffi::{ExportQuery, PART_VALUES};

    for (ordinal, expected) in candidate.iter().enumerate() {
        let bytes = result
            .export(ExportQuery {
                ordinal: ordinal as u32,
                part: PART_VALUES,
            })
            .unwrap();

        let shape = vec![expected.len() as u64];
        let expected = EncodedTensor::new(
            shape.clone(),
            expected
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        );
        let actual = EncodedTensor::new(shape, bytes);
        let verdict = compare_values(&[actual], &[expected], ComparisonPolicy::F32_IEEE);
        assert_eq!(verdict.status(), CheckStatus::Pass, "{verdict:?}");
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn finite_varied_backward_native_imports_leaves_and_completes_fresh_gradients() {
    use crate::worker::RecipeId;
    use crate::worker::ffi::{
        ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
        PART_METADATA, RunDescriptor,
    };
    use crate::worker::native::{ShapePair, decode_shape, owned_ones};

    for operation in ["pow", "pow_scalar", "fmod"] {
        let (request, ticket, expected) = finite_request(operation, 9);
        let candidate = candidate_fb_values(&request, ticket, &expected);

        let pair = ShapePair {
            left: (1, [9, 1, 1]),
            right: (ticket.rank_b(), [9, 1, 1]),
        };

        let mut owned = owned_ones(&pair, (false, 3, false)).unwrap();
        owned.set_value_pattern(ticket.pattern());

        for (descriptor, values) in owned.descriptors.iter().zip(&expected) {
            assert_eq!(descriptor.requires_grad, 1);
            for (index, expected) in values.iter().enumerate() {
                assert_eq!(
                    // SAFETY: owned retains nine initialized F32 values in each descriptor span.
                    unsafe {
                        descriptor
                            .storage
                            .add(index * 4)
                            .cast::<u32>()
                            .read_unaligned()
                    },
                    expected.to_bits()
                );
            }
        }

        let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
        let case = context
            .prepare(&CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                recipe_id: RecipeId::from_contract(operation, "1.0.0")
                    .unwrap()
                    .as_u32(),
                input_count: owned.descriptors.len() as u32,
                inputs: owned.descriptors.as_ptr(),
                attributes: request.attributes().as_ptr(),
                attributes_bytes: request.attributes().len() as u64,
            })
            .unwrap();

        let prepared = case.run(&RunDescriptor::prepare_tracked()).unwrap();
        // Prepared timed modes have metadata only: the early shim return does
        // not populate host_bytes, even though prepare_tracked sets timed=false.
        let metadata = prepared
            .export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA,
            })
            .unwrap();
        assert_eq!(decode_shape(&metadata).unwrap(), [9]);

        let forward = case.run(&RunDescriptor::forward()).unwrap();
        semantic_native_result(&forward, &candidate[..1]);

        let seed = owned_ones(
            &ShapePair {
                left: (1, [9, 1, 1]),
                right: (0, [1, 1, 1]),
            },
            (false, 0, false),
        )
        .unwrap();

        for index in 0..9 {
            assert_eq!(
                // SAFETY: seed owns nine initialized F32 values until all runs complete.
                unsafe {
                    seed.descriptors[0]
                        .storage
                        .add(index * 4)
                        .cast::<u32>()
                        .read_unaligned()
                },
                0x3f80_0000
            );
        }

        for _ in 0..2 {
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap();
            semantic_native_result(&result, &candidate);
        }
        // Cached timed seed is source-audited ones_like, not an exported ABI payload.

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::native_timed::run_timed(&request).unwrap()
        else {
            panic!("finite native FB")
        };
        assert_eq!(facts.worker_budget(), 1);
        assert_eq!(facts.admitted_workers(), 0);
        assert_eq!(facts.iterations(), 2);
        assert_eq!(facts.output_bytes(), 9 * 4);
        assert!(facts.fence_observed() && !facts.materialized_inside());
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn finite_varied_backward_keeps_empty_shapes_and_rejects_unmatched_native_scopes() {
    use crate::worker::native_timed::run_timed;
    for operation in ["pow", "pow_scalar", "fmod"] {
        let (request, _, _) = finite_request(operation, 0);
        let WorkerOutcome::Timed { facts, .. } = run_timed(&request).unwrap() else {
            panic!("empty native FB")
        };
        assert_eq!(facts.output_bytes(), 0);

        let registry = CandidateRegistry::seed().unwrap();
        let WorkerOutcome::Timed { facts, .. } = execute(&registry, &request).unwrap() else {
            panic!("empty candidate FB")
        };
        assert_eq!(facts.output_bytes(), 0);
    }
    for (operation, pattern, scope) in [
        ("pow", TimingPattern::PowVaried, TimingScope::BackwardOnly),
        (
            "pow",
            TimingPattern::PowVaried,
            TimingScope::RetainedBackward,
        ),
        (
            "pow",
            TimingPattern::PowSpecial,
            TimingScope::ForwardBackward,
        ),
        (
            "pow",
            TimingPattern::PowInteger,
            TimingScope::ForwardBackward,
        ),
        (
            "pow",
            TimingPattern::Transposed,
            TimingScope::ForwardBackward,
        ),
        (
            "fmod",
            TimingPattern::FmodSpecial,
            TimingScope::ForwardBackward,
        ),
        (
            "add",
            TimingPattern::PowVaried,
            TimingScope::ForwardBackward,
        ),
    ] {
        let ticket = TimingTicket::new(scope, 1, 1)
            .with_pattern(pattern)
            .with_shape((1, [9, 1, 1]), (1, [9, 1, 1]));

        let request = CaseRequest::new(
            "rejected-fb",
            (operation, "1.0.0"),
            (Vec::new(), Vec::new()),
        )
        .with_timing(ticket);

        assert!(
            run_timed(&request).is_err(),
            "{operation} {pattern:?} {scope:?}"
        );
    }
}

#[test]
fn structured_transposed_timing_materializes_the_declared_logical_layout() {
    let registry = CandidateRegistry::seed().unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_tracking(1)
        .with_shape((2, [33, 47, 1]), (2, [33, 47, 1]))
        .with_pattern(TimingPattern::Transposed);
    let attributes = [10u32, 2, 0, 0, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let request = CaseRequest::new(
        "structured-transpose",
        ("graph_probe", "1.0.0"),
        (attributes, Vec::new()),
    )
    .with_timing(ticket);

    let operands = operands_from(&registry, &request, ticket).unwrap();
    let inputs = materialize(&operands).unwrap();

    for input in inputs {
        assert_eq!(input.shape(), [33, 47]);
        assert_eq!(input.layout().byte_strides(), [4, 132]);
    }
}
