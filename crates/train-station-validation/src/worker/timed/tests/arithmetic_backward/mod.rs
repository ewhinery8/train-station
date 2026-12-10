//! Finite-backward intake for literal `add`, `sub`, `mul` and true `div` rows.
//!
//! Tracking 1–3 is accepted. The seed is ones cast to the output dtype (a half ones tensor when
//! the result is a half), and the published gradients are the ones-seed cotangents: unit
//! adjoints of `add`/`sub`, the factor cotangent of `mul`/true `div` (original-scalar class), the
//! half `sum_to` and the cast back to the operand dtype. A view stays forward-only. An integer or
//! Bool is not a tracked operand. Generated rows keep the empty-fixture clock.

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::correctness::half_arithmetic::{Arithmetic, Scenario, scenarios};
use crate::correctness::half_quotient::Rounding;
use crate::worker::timed::tests::test_support::comparison_request;
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn backward(operation: &'static str, row: &Scenario, demand: (u8, u32)) -> CaseRequest {
    let (tracking, workers) = demand;
    let forward = comparison_request(operation, &row.fixture);
    let ticket = forward.timing().unwrap();

    forward.with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, ticket.iterations(), workers)
            .with_tracking(tracking)
            .with_shape(
                (ticket.rank_a(), ticket.dims_a()),
                (ticket.rank_b(), ticket.dims_b()),
            ),
    )
}

/// Output, then each requested gradient, plus the prepared seed's dtype and bytes.
fn published(
    request: &CaseRequest,
) -> Result<(Vec<EncodedTensor>, String, Vec<u8>), crate::ValidationError> {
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
        let seed = hold.seed.as_ref().unwrap();
        let seed_dtype = seed.dtype().name().to_string();
        let seed_bytes = crate::worker::process::encode_tensor_bytes(seed)?;

        let iteration = super::super::work(call, ticket, (&mut hold, None))?;
        let tensors = iteration
            .tensors
            .iter()
            .map(|tensor| {
                Ok(EncodedTensor::new(
                    tensor.shape().iter().map(|&axis| axis as u64).collect(),
                    crate::worker::process::encode_tensor_bytes(tensor)?,
                ))
            })
            .collect::<Result<Vec<_>, crate::ValidationError>>()?;

        Ok((tensors, seed_dtype, seed_bytes))
    })
}

fn masks(slots: u8) -> Vec<u8> {
    let mut masks = Vec::new();
    for bit in [1u8, 2] {
        if slots & bit != 0 {
            masks.push(bit);
        }
    }

    if slots == 3 {
        masks.push(3);
    }

    masks
}

/// Plain rows that exercise each backward rule the clock must reproduce.
fn representative<'a>(
    half: &str,
    rows: &'a [(Arithmetic, Vec<Scenario>)],
) -> Vec<(&'static str, &'a Scenario)> {
    let find = |operation: Arithmetic, name: String| {
        let (_, rows) = rows.iter().find(|(kind, _)| *kind == operation).unwrap();
        named(rows, &name)
    };
    let pair =
        |operation: &'static str, kind: Arithmetic, other: &str, zeros: &str, reverse: bool| {
            (
                operation,
                find(
                    kind,
                    format!("half_{operation}_{half}_{other}_{zeros}_reverse{reverse}"),
                ),
            )
        };

    vec![
        pair("add", Arithmetic::Add, half, "zfalse_zfalse", false),
        pair("sub", Arithmetic::Sub, half, "zfalse_zfalse", false),
        pair("add", Arithmetic::Add, half, "zfalse_ztrue", false),
        pair("mul", Arithmetic::Mul, "f32", "zfalse_ztrue", false),
        pair("div", Arithmetic::Div, "f32", "zfalse_ztrue", false),
        pair("mul", Arithmetic::Mul, "f32", "zfalse_ztrue", true),
        pair("div", Arithmetic::Div, "f64", "zfalse_ztrue", false),
        (
            "mul",
            find(
                Arithmetic::Mul,
                format!("half_mul_i32_{half}_ztrue_zfalse_reversefalse"),
            ),
        ),
    ]
}

fn catalog() -> Vec<(Arithmetic, Vec<Scenario>)> {
    Arithmetic::ALL
        .into_iter()
        .map(|operation| (operation, scenarios(operation)))
        .collect()
}

#[test]
fn arithmetic_literal_backward_matches_the_ones_seed_oracle() {
    let catalog = catalog();
    for half in ["f16", "bf16"] {
        for (operation, row) in representative(half, &catalog) {
            let clock = row.clock.as_ref().expect(&row.name);
            let width = 2;

            assert_eq!(
                clock.seed.bytes().len(),
                clock.seed.shape().iter().product::<u64>() as usize * width,
                "{}",
                row.name
            );

            let one = if half == "f16" {
                train_station::F16::from_f32(1.0).0.to_le_bytes()
            } else {
                train_station::Bf16::from_f32(1.0).0.to_le_bytes()
            };

            assert!(
                clock
                    .seed
                    .bytes()
                    .chunks_exact(width)
                    .all(|element| element == one),
                "{}",
                row.name
            );

            let factor = row.rounding == Rounding::SingleElement
                && row.fixture.bases().iter().any(|base| base.dtype() != half);

            if operation == "mul" || operation == "div" {
                if row.fixture.bases()[1].dtype() != half
                    && row.fixture.tensors()[1].shape().iter().product::<usize>() <= 1
                {
                    assert!(factor, "{}", row.name);
                }
            } else {
                assert_eq!(row.rounding, Rounding::General, "{}", row.name);
            }

            for tracking in masks(row.gradient_slots()) {
                for workers in [1, 4] {
                    let request = backward(operation, row, (tracking, workers));
                    let label = format!("{} {operation} t{tracking} w{workers}", row.name);

                    assert!(
                        literal_binary_fixture(&request, request.timing().unwrap())
                            .unwrap()
                            .is_some(),
                        "{label}"
                    );

                    let (outputs, seed_dtype, seed_bytes) = published(&request).unwrap();
                    assert_eq!(seed_dtype, row.half, "{label}");
                    assert_eq!(seed_bytes, clock.seed.bytes(), "{label}");
                    assert_eq!(
                        outputs[0].bytes(),
                        row.expected.as_ref().unwrap().bytes(),
                        "{label}"
                    );

                    let mut next = 1;
                    for (index, cotangent) in [clock.first.as_ref(), clock.second.as_ref()]
                        .into_iter()
                        .enumerate()
                    {
                        if tracking & (1 << index) == 0 {
                            continue;
                        }
                        let cotangent = cotangent.unwrap();
                        let gradient = &outputs[next];

                        assert_eq!(
                            cotangent.dtype,
                            row.fixture.bases()[index].dtype(),
                            "{label}"
                        );
                        assert_eq!(gradient.bytes(), cotangent.expected.bytes(), "{label}");
                        assert_eq!(gradient.shape(), cotangent.expected.shape(), "{label}");

                        let mut flipped = gradient.bytes().to_vec();
                        flipped[0] ^= 1;
                        assert_ne!(gradient.bytes(), flipped.as_slice(), "{label}");
                        next += 1;
                    }

                    assert_eq!(outputs.len(), next, "{label}");

                    let registry = CandidateRegistry::seed().unwrap();
                    let WorkerOutcome::Timed { facts, .. } =
                        super::super::execute(&registry, &request).unwrap()
                    else {
                        panic!("timed backward {label}");
                    };

                    let bytes: usize = outputs.iter().map(|tensor| tensor.bytes().len()).sum();
                    assert_eq!(facts.output_bytes(), bytes as u64, "{label}");
                    assert!(
                        facts.fence_observed()
                            && !facts.work_skipped()
                            && !facts.materialized_inside(),
                        "{label}"
                    );
                }
            }
        }
    }
}

#[test]
fn arithmetic_literal_backward_rejects_views_nondifferentiable_tracking_and_other_clocks() {
    let add = scenarios(Arithmetic::Add);
    let mul = scenarios(Arithmetic::Mul);
    let row = named(&add, "half_add_f16_f16_zfalse_zfalse_reversefalse");
    let integer = named(&mul, "half_mul_i32_f16_ztrue_zfalse_reversefalse");
    let boolean = named(&add, "half_add_bool_f16_zfalse_zfalse_reversefalse");

    let valid = backward("add", row, (3, 1));
    let ticket = valid.timing().unwrap();

    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![3], vec![0; 6])),
        valid.clone().with_force_path("add_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(ticket.with_pattern(TimingPattern::Transposed)),
        backward("add", row, (0, 1)),
        backward("add", row, (4, 1)),
        backward("add", row, (7, 1)),
    ];

    for scope in [
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
        TimingScope::ProcessCold,
        TimingScope::ForwardWarm,
    ] {
        bad.push(
            valid.clone().with_timing(
                TimingTicket::new(scope, 1, 1)
                    .with_tracking(3)
                    .with_shape((1, [3, 1, 1]), (1, [3, 1, 1])),
            ),
        );
    }

    for operation in ["eq", "ne", "lt", "le", "gt", "ge"] {
        bad.push(backward(operation, row, (3, 1)));
    }

    for tracking in [1, 3] {
        bad.push(backward("mul", integer, (tracking, 1)));
        bad.push(backward("add", boolean, (tracking, 1)));
    }
    bad.push(backward("sub", boolean, (2, 1)));

    let registry = CandidateRegistry::seed().unwrap();
    for request in &bad {
        let ticket = request.timing().unwrap();
        let label = format!("{} {ticket:?}", request.operation_name());

        assert_eq!(
            literal_binary_fixture(request, ticket).unwrap_err().kind(),
            crate::ValidationErrorKind::Setup,
            "{label}"
        );
        assert_eq!(
            super::super::execute(&registry, request)
                .unwrap_err()
                .kind(),
            crate::ValidationErrorKind::Setup,
            "{label}"
        );
        #[cfg(feature = "libtorch-reference")]
        assert!(
            crate::worker::probe_native_timed(request).is_err(),
            "{label}"
        );
    }

    let forward = comparison_request("add", &transposed());
    assert!(
        literal_binary_fixture(&forward, forward.timing().unwrap())
            .unwrap()
            .is_some()
    );
    assert!(super::super::execute(&registry, &forward).is_ok());

    let view = forward.with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
            .with_tracking(3)
            .with_shape((2, [2, 2, 1]), (1, [1, 1, 1])),
    );

    assert!(literal_binary_fixture(&view, view.timing().unwrap()).is_err());
    assert!(super::super::execute(&registry, &view).is_err());
    #[cfg(feature = "libtorch-reference")]
    assert!(crate::worker::probe_native_timed(&view).is_err());

    // Rounded division gained a literal backward clock with present-zero gradients.
    for (request, output_bytes) in [
        (valid, 18),
        (backward("add", row, (1, 1)), 12),
        (backward("add", row, (2, 1)), 12),
        (backward("mul", integer, (2, 1)), 12),
        (backward("add", boolean, (2, 1)), 12),
        (backward("div_trunc", row, (3, 1)), 18),
    ] {
        assert_completed_backward(&registry, &request, output_bytes);
    }
}

fn assert_completed_backward(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    output_bytes: u64,
) {
    let ticket = request.timing().unwrap();
    assert!(literal_binary_fixture(request, ticket).unwrap().is_some());
    let WorkerOutcome::Timed { facts, .. } = super::super::execute(registry, request).unwrap()
    else {
        panic!("timed backward {}", request.operation_name());
    };

    assert_eq!(facts.output_bytes(), output_bytes);
    assert_eq!(facts.iterations(), ticket.iterations());
    assert!(facts.fence_observed());
    assert!(!facts.work_skipped() && !facts.reused_ready() && !facts.materialized_inside());
}

#[test]
fn generated_arithmetic_backward_keeps_the_empty_fixture_clock() {
    let registry = CandidateRegistry::seed().unwrap();
    for operation in ["add", "sub", "mul", "div"] {
        let request = CaseRequest::new("generated", (operation, "1.0.0"), (vec![], vec![]))
            .with_timing(
                TimingTicket::new(TimingScope::ForwardBackward, 2, 1)
                    .with_tracking(3)
                    .with_shape((1, [4, 1, 1]), (1, [4, 1, 1])),
            );
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap())
                .unwrap()
                .is_none(),
            "{operation}"
        );
        assert!(
            super::super::execute(&registry, &request).is_ok(),
            "{operation}"
        );
    }
}

#[test]
fn arithmetic_literal_backward_receipts_reject_missing_work_fence_and_reused_ready() {
    let catalog = catalog();
    let add = catalog
        .iter()
        .find(|(operation, _)| *operation == Arithmetic::Add)
        .unwrap();
    let request = backward(
        "add",
        named(&add.1, "half_add_f16_f16_zfalse_zfalse_reversefalse"),
        (3, 1),
    );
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

fn transposed() -> Fixture {
    let bytes: Vec<u8> = [1.5f32, 2.5, 3.5, 4.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let base = StorageBase::typed("left", "f32", (vec![2, 2], bytes));
    let left = FixtureTensor::new(
        "left",
        TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![4, 8],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "left".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );

    let right = StorageBase::typed("right", "f32", (vec![1], 2.0f32.to_le_bytes().to_vec()));
    let right_tensor = FixtureTensor::new(
        "right",
        TensorLayout {
            shape: vec![1],
            byte_strides: vec![4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "right".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    Fixture::new(vec![base, right], vec![left, right_tensor])
}

#[cfg(feature = "libtorch-reference")]
mod native;
