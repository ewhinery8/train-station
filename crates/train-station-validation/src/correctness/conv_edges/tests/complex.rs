//! The same bounds judge candidate/native values, all requested slots, and planted faults.
use train_station::{BackwardOptions, C64, C128, Tensor};

use super::super::{complex_cases, complex_oracle};
use crate::correctness::SeedCase;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, GradSlot, ProtocolLimits};

fn cases() -> Vec<SeedCase> {
    let mut result = complex_cases::rms_cases().unwrap();

    for family in ["conv1d", "conv2d"] {
        result.extend(
            crate::correctness::conv::cases(family)
                .unwrap()
                .into_iter()
                .filter(|case| matches!(case.fixture.bases()[0].dtype(), "c64" | "c128")),
        );
    }

    result
}

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn candidate(case: &SeedCase, shape: &[u64]) -> (Vec<EncodedTensor>, Vec<GradSlot>) {
    let imported = case
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: case.contract.name(),
            version: case.contract.semantic_version(),
            attributes: &case.attributes,
            inputs: &imported.inputs,
        })
        .unwrap();

    if case.derivative_order != 0 {
        let shape: Vec<_> = shape.iter().map(|&extent| extent as usize).collect();
        let values = case.seed_wide.as_ref().unwrap().as_chunks::<2>().0;

        let seed = if case.fixture.bases()[0].dtype() == "c64" {
            Tensor::from_iter(
                values
                    .iter()
                    .map(|pair| C64::new(pair[0] as f32, pair[1] as f32)),
                &shape,
            )
            .unwrap()
        } else {
            Tensor::from_iter(
                values.iter().map(|pair| C128::new(pair[0], pair[1])),
                &shape,
            )
            .unwrap()
        };

        outputs[0]
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();
    }

    let gradients = if case.derivative_order == 0 {
        Vec::new()
    } else {
        imported
            .leaves
            .iter()
            .map(|leaf| match leaf {
                None => GradSlot::Unused,
                Some(leaf) => {
                    let gradient = leaf.grad().expect("complex requested leaf");
                    assert_eq!(gradient.dtype(), leaf.dtype());
                    GradSlot::Defined(encoded(&gradient))
                }
            })
            .collect()
    };

    (outputs.iter().map(encoded).collect(), gradients)
}

#[test]
fn dtype_complex_conv_and_rms_forward_and_seeded_vjps_match_real_coordinate_oracles() {
    for case in cases().iter().filter(|case| !case.expected_error) {
        let targets = complex_oracle::targets(case).unwrap();
        let (outputs, gradients) = candidate(case, &targets.shape);
        let dtype = case.fixture.bases()[0].dtype();

        assert_eq!(outputs.len(), 1, "{}", case.case_id);
        assert_eq!(outputs[0].shape(), targets.shape, "{}", case.case_id);
        assert!(
            complex_oracle::accepts(dtype, &outputs[0], &targets.output),
            "{} forward",
            case.case_id
        );

        if case.derivative_order != 0 {
            assert!(
                complex_oracle::gradients_accept(case, &gradients, &targets),
                "{} VJP",
                case.case_id
            );
        }
    }
}

#[test]
fn dtype_complex_oracle_rejects_component_shape_slot_and_conjugation_faults() {
    for case in cases().iter().filter(|case| {
        !case.expected_error
            && (case.scenario.ends_with("grouped_bias")
                || case.scenario.ends_with("rms_tail")
                || case.scenario.ends_with("n10_expanded_heap_leaf"))
    }) {
        let targets = complex_oracle::targets(case).unwrap();
        let (outputs, gradients) = candidate(case, &targets.shape);
        let dtype = case.fixture.bases()[0].dtype();

        let mut values = complex_cases::decode(dtype, outputs[0].bytes());
        values[0] += 1.0;
        let fault =
            EncodedTensor::new(targets.shape.clone(), complex_cases::encode(dtype, &values));
        assert!(!complex_oracle::accepts(dtype, &fault, &targets.output));

        let width_fault = EncodedTensor::new(targets.shape.clone(), fault.bytes()[1..].to_vec());
        assert!(!complex_oracle::accepts(
            dtype,
            &width_fault,
            &targets.output
        ));

        if case.derivative_order == 0 {
            continue;
        }

        let mut wrong_slots = gradients.clone();
        wrong_slots[0] = GradSlot::Unused;
        assert!(!complex_oracle::gradients_accept(
            case,
            &wrong_slots,
            &targets
        ));

        let GradSlot::Defined(gradient) = &gradients[0] else {
            panic!("tracked input");
        };

        let mut coordinates = complex_cases::decode(dtype, gradient.bytes());
        for pair in coordinates.as_chunks_mut::<2>().0 {
            pair[1] = -pair[1];
        }

        let mut conjugated = gradients.clone();
        conjugated[0] = GradSlot::Defined(EncodedTensor::new(
            gradient.shape().to_vec(),
            complex_cases::encode(dtype, &coordinates),
        ));
        assert!(!complex_oracle::gradients_accept(
            case,
            &conjugated,
            &targets
        ));

        let mut wrong_shape = gradients.clone();
        wrong_shape[0] = GradSlot::Defined(EncodedTensor::new(
            vec![gradient.bytes().len() as u64],
            gradient.bytes().to_vec(),
        ));
        assert!(!complex_oracle::gradients_accept(
            case,
            &wrong_shape,
            &targets
        ));

        if case.scenario.ends_with("n10_expanded_heap_leaf") {
            let mut overwritten = gradients.clone();
            overwritten[0] = GradSlot::Defined(EncodedTensor::new(
                gradient.shape().to_vec(),
                complex_cases::encode(dtype, &targets.gradients[0].values[..coordinates.len()]),
            ));
            assert!(!complex_oracle::gradients_accept(
                case,
                &overwritten,
                &targets
            ));
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn dtype_complex_native_acceptance_and_nonuniform_vjps_match_independent_bounds() {
    use crate::worker::{CaseRequest, RunKind, WorkerOutcome, probe_native_case};

    for case in cases().iter().filter(|case| !case.expected_error) {
        let targets = complex_oracle::targets(case).unwrap();
        let dtype = case.fixture.bases()[0].dtype();

        let mut request = CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes.clone(), case.fixture.encode().unwrap()),
        );

        if case.derivative_order != 0 {
            request = request
                .with_run_kind(RunKind::Vjp)
                .with_seed(EncodedTensor::new(
                    targets.shape.clone(),
                    complex_cases::encode(dtype, case.seed_wide.as_ref().unwrap()),
                ));
        }

        let (outputs, grads) = match probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap() {
            WorkerOutcome::Outputs(outputs) => {
                assert_eq!(
                    case.derivative_order, 0,
                    "{} native VJP reply",
                    case.case_id
                );
                (outputs, Vec::new())
            }
            WorkerOutcome::Checked { outputs, grads, .. } => {
                assert_ne!(
                    case.derivative_order, 0,
                    "{} native forward reply",
                    case.case_id
                );
                (outputs, grads)
            }
            outcome => panic!("{} native refusal: {outcome:?}", case.case_id),
        };

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape(), targets.shape);
        assert!(
            complex_oracle::accepts(dtype, &outputs[0], &targets.output),
            "{} native forward",
            case.case_id
        );

        if case.derivative_order != 0 {
            assert!(
                complex_oracle::gradients_accept(case, &grads, &targets),
                "{} native VJP",
                case.case_id
            );
        }
    }
}
