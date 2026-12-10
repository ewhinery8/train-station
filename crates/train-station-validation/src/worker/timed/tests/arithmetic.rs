//! Forward intake for the per-row `add`, `sub`, `mul` and true `div` literals. A row is literal
//! only when it carries a fixture; generated F32, F64 and `_int` rows stay on the frozen path.
//! The candidate is the generic `Tensor` call (`left.add(right)` and its siblings). Finite
//! backward of these rows is `timed_arithmetic_backward_tests`.

use train_station::Tensor;

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, StorageBase};

const ARITHMETIC: [&str; 4] = ["add", "sub", "mul", "div"];

fn pair(left: (&str, Vec<usize>, Vec<u8>), right: (&str, Vec<usize>, Vec<u8>)) -> Fixture {
    let width = |dtype: &str| match dtype {
        "bool" | "i8" | "u8" => 1isize,
        "f16" | "bf16" => 2,
        "f32" | "i32" => 4,
        _ => 8,
    };
    let tensor =
        |name: &str, dtype: &str, shape: &[usize]| contiguous(name, name, (shape, width(dtype)));
    Fixture::new(
        vec![
            StorageBase::typed("left", left.0, (left.1.clone(), left.2)),
            StorageBase::typed("right", right.0, (right.1.clone(), right.2)),
        ],
        vec![
            tensor("left", left.0, &left.1),
            tensor("right", right.0, &right.1),
        ],
    )
}

fn output_bytes(operation: &'static str, fixture: &Fixture) -> Vec<u8> {
    let request = comparison_request(operation, fixture);
    let literal = literal_binary_fixture(&request, request.timing().unwrap())
        .unwrap()
        .unwrap();

    assert_eq!(literal.encode().unwrap(), fixture.encode().unwrap());
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = super::super::runtime_for(1).unwrap();
    let bytes = runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &[],
            literal: Some(&literal),
        };
        let hold = super::super::setup_hold(call, request.timing().unwrap())?;
        let (outputs, _, _) = super::super::invoke(call, &hold.prepared)?;
        crate::worker::process::encode_tensor_bytes(&outputs[0])
    });
    bytes.unwrap()
}

#[test]
fn the_four_names_are_literal_only_on_a_row_that_carries_a_fixture() {
    for operation in ARITHMETIC {
        assert!(
            !crate::worker::is_exact_literal_binary(operation),
            "{operation}"
        );
        assert!(
            crate::worker::is_literal_binary_row(operation, true),
            "{operation}"
        );
        assert!(
            !crate::worker::is_literal_binary_row(operation, false),
            "{operation}"
        );
    }
    for operation in [
        "add_f64", "sub_f64", "mul_f64", "div_f64", "add_int", "sub_int", "mul_int", "div_int",
    ] {
        assert!(
            !crate::worker::is_literal_binary_row(operation, true),
            "{operation}"
        );
        assert!(
            !crate::worker::is_literal_binary_row(operation, false),
            "{operation}"
        );
    }
    for operation in ["eq", "ne", "lt", "le", "gt", "ge", "div_trunc"] {
        assert!(
            crate::worker::is_literal_binary_row(operation, false),
            "{operation}"
        );
    }

    assert!(crate::worker::is_literal_binary_row("fmod", true));
    assert!(!crate::worker::is_literal_binary_row("fmod", false));
}

/// An `i64` `2049` plus an `f16` `1.5` used to miss the clock: the intake declined the fixture,
/// so the generated path timed F32 ones (`1 + 1`, four output bytes) and never read `2049`.
/// The clock now publishes the generic `left.add(&right)` half result (two bytes).
#[test]
fn an_integer_half_add_reaches_the_generic_add_call() {
    let fixture = pair(
        ("i64", vec![1], 2049i64.to_le_bytes().to_vec()),
        (
            "f16",
            vec![1],
            train_station::F16::from_f32(1.5).0.to_le_bytes().to_vec(),
        ),
    );

    let request = comparison_request("add", &fixture);
    let bytes = output_bytes("add", &fixture);
    let expected = Tensor::from_slice(&[2049i64])
        .unwrap()
        .add(&Tensor::from_slice(&[train_station::F16::from_f32(1.5)]).unwrap())
        .unwrap();
    let expected = crate::worker::process::encode_tensor_bytes(&expected).unwrap();

    assert_eq!(bytes, expected);
    assert_eq!(bytes.len(), 2);

    let registry = CandidateRegistry::seed().unwrap();
    let WorkerOutcome::Timed { facts, .. } = super::super::execute(&registry, &request).unwrap()
    else {
        panic!("timed add");
    };
    assert_eq!(facts.output_bytes(), 2);
    assert!(facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside());
}

/// Class B is the single-element second operand. `mul` and true `div` read that operand's
/// original value: `2049` is not the `f16` conversion `2048`. The clock matches `Tensor::mul`
/// and `Tensor::div`, and those bytes differ from the converted-factor call.
#[test]
fn class_b_mul_and_div_match_the_generic_call() {
    let left_bytes: Vec<u8> = [1.5f32, 2.0]
        .into_iter()
        .flat_map(|value| train_station::F16::from_f32(value).0.to_le_bytes())
        .collect();
    let fixture = pair(
        ("f16", vec![2], left_bytes),
        ("i32", vec![1], 2049i32.to_le_bytes().to_vec()),
    );

    let left = Tensor::from_slice(&[
        train_station::F16::from_f32(1.5),
        train_station::F16::from_f32(2.0),
    ])
    .unwrap();
    let right = Tensor::from_slice(&[2049i32]).unwrap();
    let converted = Tensor::from_slice(&[train_station::F16::from_f32(2049.0)]).unwrap();
    let encode = |tensor: &Tensor| crate::worker::process::encode_tensor_bytes(tensor).unwrap();

    assert_ne!(
        encode(&left.mul(&right).unwrap()),
        encode(&left.mul(&converted).unwrap())
    );

    for (operation, expected) in [
        ("mul", left.mul(&right).unwrap()),
        ("div", left.div(&right).unwrap()),
    ] {
        let bytes = output_bytes(operation, &fixture);
        assert_eq!(bytes, encode(&expected), "{operation}");
        assert_eq!(bytes.len(), 4, "{operation}");
    }
}

#[test]
fn sub_of_a_half_and_an_integer_matches_the_generic_call() {
    let fixture = pair(
        (
            "f16",
            vec![2],
            [4.0f32, 1.0]
                .into_iter()
                .flat_map(|value| train_station::F16::from_f32(value).0.to_le_bytes())
                .collect(),
        ),
        ("i32", vec![1], 1i32.to_le_bytes().to_vec()),
    );

    let left = Tensor::from_slice(&[
        train_station::F16::from_f32(4.0),
        train_station::F16::from_f32(1.0),
    ])
    .unwrap();
    let right = Tensor::from_slice(&[1i32]).unwrap();

    let expected = crate::worker::process::encode_tensor_bytes(&left.sub(&right).unwrap()).unwrap();
    assert_eq!(output_bytes("sub", &fixture), expected);
}

#[test]
fn generated_arithmetic_rows_keep_the_empty_fixture_path() {
    for operation in ARITHMETIC {
        for scope in [
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            for tracking in [0, 3] {
                let request = CaseRequest::new("generated", (operation, "1.0.0"), (vec![], vec![]))
                    .with_timing(
                        TimingTicket::new(scope, 2, 1)
                            .with_tracking(tracking)
                            .with_shape((1, [8, 1, 1]), (1, [8, 1, 1])),
                    );
                assert!(
                    literal_binary_fixture(&request, request.timing().unwrap())
                        .unwrap()
                        .is_none(),
                    "{operation} {scope:?} {tracking}"
                );
            }
        }
    }
}

#[test]
fn arithmetic_literals_reject_malformed_clocks_and_bool_subtraction() {
    let fixture = pair(
        ("f32", vec![2], 1f32.to_le_bytes().repeat(2)),
        ("f32", vec![2], 1f32.to_le_bytes().repeat(2)),
    );
    let valid = comparison_request("add", &fixture);
    let ticket = valid.timing().unwrap();

    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        valid.clone().with_force_path("add_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(ticket.with_tracking(1)),
        valid.clone().with_timing(ticket.with_tracking(3)),
        valid.clone().with_timing(ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(ticket.with_pattern(TimingPattern::Transposed)),
        valid
            .clone()
            .with_timing(ticket.with_shape((1, [3, 1, 1]), (1, [1, 1, 1]))),
    ];

    for operation in ARITHMETIC {
        // Forward and backward at tracking 1–3 is the finite-backward clock. Tracking 0 is not,
        // and the backward-only, retained and cold clocks have no literal form.
        bad.push(
            comparison_request(operation, &fixture).with_timing(
                TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
                    .with_tracking(0)
                    .with_shape((1, [2, 1, 1]), (1, [2, 1, 1])),
            ),
        );
        for scope in [
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            for tracking in [0, 1, 3] {
                bad.push(
                    comparison_request(operation, &fixture).with_timing(
                        TimingTicket::new(scope, 1, 1)
                            .with_tracking(tracking)
                            .with_shape((1, [2, 1, 1]), (1, [2, 1, 1])),
                    ),
                );
            }
        }
    }

    let bools = pair(
        ("bool", vec![2], vec![1, 0]),
        (
            "f16",
            vec![2],
            train_station::F16::from_f32(1.0).0.to_le_bytes().repeat(2),
        ),
    );
    bad.push(comparison_request("sub", &bools));

    let registry = CandidateRegistry::seed().unwrap();
    for request in &bad {
        assert!(
            literal_binary_fixture(request, request.timing().unwrap()).is_err(),
            "{}",
            request.case_id()
        );
        assert!(super::super::execute(&registry, request).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(request).is_err());
    }

    // The same Bool fixture is a legal `add`.
    assert!(
        literal_binary_fixture(
            &comparison_request("add", &bools),
            comparison_request("add", &bools).timing().unwrap()
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn arithmetic_receipts_reject_missing_work_fence_and_reused_ready() {
    let fixture = pair(
        ("f32", vec![2], 1.5f32.to_le_bytes().repeat(2)),
        ("f32", vec![1], 2.0f32.to_le_bytes().to_vec()),
    );
    let request = comparison_request("mul", &fixture);
    let registry = CandidateRegistry::seed().unwrap();

    for mutant in [
        TimingMutant::SkipWork,
        TimingMutant::OmitFence,
        TimingMutant::ReuseReady,
        TimingMutant::MaterializeInsideTimer,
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

        assert!(!verdict.speed_eligible && !verdict.oracle_eligible);
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_retirement_follows_the_literal_row_for_the_four_recipes() {
    let fixture = pair(
        ("f32", vec![2], 1f32.to_le_bytes().repeat(2)),
        ("f32", vec![1], 2f32.to_le_bytes().to_vec()),
    );

    for operation in ARITHMETIC {
        let literal = comparison_request(operation, &fixture);
        let (decoded, completed) =
            super::super::native_fixture(&literal, literal.timing().unwrap()).unwrap();
        assert!(decoded.is_some() && completed, "{operation}");

        for suffix in ["", "_int", "_f64"] {
            let generated = format!("{operation}{suffix}");
            let row =
                CaseRequest::new("generated", (generated.as_str(), "1.0.0"), (vec![], vec![]))
                    .with_timing(
                        TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
                            .with_tracking(3)
                            .with_shape((1, [2, 1, 1]), (1, [2, 1, 1])),
                    );
            let (decoded, completed) =
                super::super::native_fixture(&row, row.timing().unwrap()).unwrap();
            assert!(decoded.is_none() && !completed, "{generated}");
        }
    }

    let eq = comparison_request("eq", &fixture);
    assert!(
        super::super::native_fixture(&eq, eq.timing().unwrap())
            .unwrap()
            .0
            .is_some()
    );
    assert!(
        !super::super::native_fixture(&eq, eq.timing().unwrap())
            .unwrap()
            .1
    );
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_literal_add_retires_the_half_result_inside_the_clock() {
    let fixture = pair(
        ("i64", vec![1], 2049i64.to_le_bytes().to_vec()),
        (
            "f16",
            vec![1],
            train_station::F16::from_f32(1.5).0.to_le_bytes().to_vec(),
        ),
    );
    let request = comparison_request("add", &fixture);

    let WorkerOutcome::Timed { facts, .. } = crate::worker::probe_native_timed(&request).unwrap()
    else {
        panic!("native add");
    };

    assert_eq!(facts.output_bytes(), 2);
    assert!(facts.fence_observed());

    let faulty = request.clone().with_timing(
        request
            .timing()
            .unwrap()
            .with_mutant(TimingMutant::SkipWork),
    );
    assert!(crate::worker::probe_native_timed(&faulty).is_err());
}
