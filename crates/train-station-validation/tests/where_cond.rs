//! Typed where worker coverage and independent encoded source-map checks.

#[path = "common/mod.rs"]
mod common;

use train_station_validation::correctness::{CheckKind, seed_cases_for, shipping_ledger};
use train_station_validation::worker::{
    CaseRequest, EncodedTensor, GradSlot, RunKind, WorkerOutcome, WorkerRole,
};

fn expected(case: &train_station_validation::correctness::SeedCase) -> EncodedTensor {
    let bases = case.fixture.bases();
    let broadcast = case.scenario.contains("broadcast")
        || case.scenario.contains("demand_taken")
        || case.scenario.contains("demand_other");

    let shape: Vec<_> = if broadcast {
        vec![2, 3]
    } else {
        bases[0]
            .shape()
            .iter()
            .map(|&extent| extent as u64)
            .collect()
    };

    let count = shape.iter().product::<u64>() as usize;

    let width = match bases[0].dtype() {
        "bool" | "i8" | "u8" => 1,
        "i16" | "u16" | "f16" | "bf16" => 2,
        "i32" | "u32" | "f32" => 4,
        "i64" | "u64" | "f64" | "c64" => 8,
        _ => 16,
    };

    let bytes = (0..count)
        .flat_map(|index| {
            let mask_index = if broadcast { index % 3 } else { index };
            let taken = bases[1].bytes()[mask_index] != 0;
            let branch = if taken { 0 } else { 2 };

            let source = if broadcast {
                if taken { index / 3 } else { index % 3 }
            } else {
                index
            };

            bases[branch].bytes()[source * width..(source + 1) * width]
                .iter()
                .copied()
        })
        .collect();

    EncodedTensor::new(shape, bytes)
}

fn encode(dtype: &str, (real, imaginary): (f64, f64)) -> Vec<u8> {
    match dtype {
        "f32" => (real as f32).to_le_bytes().to_vec(),
        "f64" => real.to_le_bytes().to_vec(),
        "bf16" => (((real as f32).to_bits() >> 16) as u16)
            .to_le_bytes()
            .to_vec(),
        "f16" => {
            let bits = (real as f32).to_bits();
            let half = if real == 0.0 {
                0
            } else {
                ((bits >> 16) as u16 & 0x8000)
                    | (((((bits >> 23) & 255) - 112) as u16) << 10)
                    | ((bits >> 13) as u16 & 1023)
            };
            half.to_le_bytes().to_vec()
        }
        "c64" => [
            (real as f32).to_le_bytes(),
            (imaginary as f32).to_le_bytes(),
        ]
        .concat(),
        "c128" => [real.to_le_bytes(), imaginary.to_le_bytes()].concat(),
        _ => unreachable!("gradient dtype"),
    }
}

fn gradient_body(
    case: &train_station_validation::correctness::SeedCase,
) -> (EncodedTensor, Vec<GradSlot>) {
    let output = expected(case);
    let count = output.shape().iter().product::<u64>() as usize;
    let dtype = case.fixture.bases()[0].dtype();
    let broadcast = output.shape().len() == 2;

    let seeds: Vec<_> = (0..count)
        .map(|index| {
            let real = [0.5, -2.0, 1.25, 4.0, -0.5, 2.0][index % 6];
            (
                real,
                if dtype.starts_with('c') {
                    -real * 0.5
                } else {
                    0.0
                },
            )
        })
        .collect();

    let seed_dtype = if matches!(dtype, "f16" | "bf16") {
        "f32"
    } else {
        dtype
    };

    let seed = EncodedTensor::new(
        output.shape().to_vec(),
        seeds
            .iter()
            .flat_map(|&value| encode(seed_dtype, value))
            .collect(),
    );

    let gradients = case
        .fixture
        .tensors()
        .iter()
        .enumerate()
        .map(|(branch, tensor)| {
            if tensor.leaf_id().is_none() {
                return GradSlot::Unused;
            }

            let mut values = vec![(0.0, 0.0); tensor.shape().iter().product()];
            for (index, value) in seeds.iter().enumerate() {
                let mask = if broadcast { index % 3 } else { index };
                let taken = case.fixture.bases()[1].bytes()[mask] != 0;

                if taken != (branch == 0) {
                    continue;
                }

                let destination = if broadcast {
                    if taken { index / 3 } else { index % 3 }
                } else {
                    index
                };

                values[destination].0 += value.0;
                values[destination].1 += value.1;
            }

            GradSlot::Defined(EncodedTensor::new(
                tensor.shape().iter().map(|&extent| extent as u64).collect(),
                values
                    .into_iter()
                    .flat_map(|value| encode(dtype, value))
                    .collect(),
            ))
        })
        .collect();

    (seed, gradients)
}

#[test]
fn typed_where_cases_ledger_encodings_and_fault_rejection() {
    let cases = seed_cases_for("where_cond", false).unwrap();
    let cases: Vec<_> = cases
        .iter()
        .filter(|case| case.scenario.starts_with("typed_where_"))
        .collect();

    assert_eq!(cases.len(), 144);
    assert_eq!(
        cases
            .iter()
            .filter(|case| case.derivative_order == 1)
            .count(),
        42
    );

    let ledger = shipping_ledger();
    let mut candidate = common::selection_rows::worker(
        &common::candidate_bin(),
        WorkerRole::Candidate,
        train_station_validation::worker::ProtocolLimits::DEFAULT,
    );
    #[cfg(feature = "libtorch-reference")]
    let mut reference = common::selection_rows::worker(
        &common::reference_bin(),
        WorkerRole::Reference,
        train_station_validation::worker::ProtocolLimits::DEFAULT,
    );

    for case in cases {
        assert!(case.checks.contains(&CheckKind::AccuracyOracle));
        assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
        for id in &case.obligation_ids {
            assert!(ledger.rows().iter().any(|row| row.id() == id));
        }

        let request = CaseRequest::new(
            &case.case_id,
            ("where_cond", "1.0.0"),
            (Vec::new(), case.fixture.encode().unwrap()),
        );

        let actual = candidate.execute(&request).unwrap();
        let outputs = match actual {
            WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
            other => panic!("{}: {other:?}", case.case_id),
        };

        let expected = expected(case);
        assert_eq!(
            outputs.as_slice(),
            std::slice::from_ref(&expected),
            "{}",
            case.case_id
        );

        if !expected.bytes().is_empty() {
            let mut corrupt = expected.bytes().to_vec();
            corrupt[0] ^= 1;
            assert_ne!(
                outputs,
                [EncodedTensor::new(expected.shape().to_vec(), corrupt)]
            );
        }

        #[cfg(feature = "libtorch-reference")]
        if !matches!(case.fixture.bases()[0].dtype(), "i128" | "u128") {
            let native = reference.execute(&request).unwrap();
            let native = match native {
                WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
                other => panic!("{} native: {other:?}", case.case_id),
            };
            assert_eq!(outputs, native, "{} native", case.case_id);
        }

        if case.derivative_order == 1 {
            let (seed, gradients) = gradient_body(case);
            let request = request.with_run_kind(RunKind::Vjp).with_seed(seed);

            let actual = candidate.execute(&request).unwrap();
            let WorkerOutcome::Checked { grads, .. } = actual else {
                panic!("{} VJP: {actual:?}", case.case_id);
            };

            assert_eq!(grads, gradients, "{} VJP", case.case_id);

            let mut corrupt = gradients.clone();
            let branch = if case.fixture.tensors()[0].leaf_id().is_some() {
                0
            } else {
                2
            };
            corrupt[branch] = GradSlot::Unused;
            assert_ne!(grads, corrupt, "{} VJP fault", case.case_id);

            #[cfg(feature = "libtorch-reference")]
            {
                let native = reference.execute(&request).unwrap();
                let WorkerOutcome::Checked { grads: native, .. } = native else {
                    panic!("{} native VJP: {native:?}", case.case_id);
                };
                assert_eq!(grads, native, "{} native VJP", case.case_id);
            }
        }
    }

    candidate.shutdown().unwrap();
    #[cfg(feature = "libtorch-reference")]
    reference.shutdown().unwrap();
}
