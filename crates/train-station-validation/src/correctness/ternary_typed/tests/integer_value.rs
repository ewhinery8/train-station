//! Nondefault integer Scalars use the public operation and the existing native recipe.

use crate::correctness::ternary_typed::same;
use crate::worker::process::encode_outputs;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, WorkerOutcome};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(dtype: &str, shape: &[usize], exact: i64) -> Fixture {
    let width = crate::fixture::width_of_name(dtype);
    let count: usize = shape.iter().product();
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (slot, values) in [vec![exact; count], vec![1; count], vec![1]]
        .into_iter()
        .enumerate()
    {
        let name = format!("input{slot}");
        let shape = if slot == 2 {
            vec![1; shape.len()]
        } else {
            shape.to_vec()
        };
        let byte_strides = vec![width as isize; shape.len()];
        let bytes = values
            .into_iter()
            .flat_map(|value| value.to_le_bytes()[..width].to_vec())
            .collect();
        bases.push(StorageBase::typed(&name, dtype, (shape.clone(), bytes)));
        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape,
                byte_strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn expected(dtype: &str, shape: &[usize], value: i64) -> EncodedTensor {
    let width = crate::fixture::width_of_name(dtype);
    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        (0..shape.iter().product::<usize>())
            .flat_map(|_| value.to_le_bytes()[..width].to_vec())
            .collect(),
    )
}

#[test]
fn integer_addcmul_values_keep_dtype_and_match_exact_oracles_in_three_shapes() {
    let registry = CandidateRegistry::seed().unwrap();

    for dtype in ["i8", "u8", "i16", "i32", "i64"] {
        for shape in [&[4][..], &[0][..], &[][..]] {
            let inputs = fixture(dtype, shape, 2).import().unwrap();

            for value in [0i64, 2, 3] {
                let output = inputs[0]
                    .addcmul_scaled(&inputs[1], &inputs[2], value)
                    .unwrap();
                assert_eq!(output.dtype().name(), dtype);
                let WorkerOutcome::Outputs(outputs) = encode_outputs(&[output]).unwrap() else {
                    panic!("forward outputs");
                };

                let oracle = expected(dtype, shape, 2 + value);
                assert!(
                    same(dtype, &outputs[0], &oracle),
                    "{dtype}/{shape:?}/{value}"
                );

                let candidate = registry
                    .invoke(CandidateCall {
                        name: "addcmul",
                        version: "1.0.0",
                        attributes: &value.to_le_bytes(),
                        inputs: &inputs,
                    })
                    .unwrap();
                assert_eq!(candidate[0].dtype().name(), dtype);
                let WorkerOutcome::Outputs(candidate) = encode_outputs(&candidate).unwrap() else {
                    panic!("candidate forward outputs");
                };
                assert!(same(dtype, &candidate[0], &oracle));

                let mut fault = oracle.bytes().to_vec();
                if fault.is_empty() {
                    fault.push(1);
                } else {
                    fault[0] ^= 1;
                }

                assert!(!same(
                    dtype,
                    &EncodedTensor::new(oracle.shape().to_vec(), fault),
                    &oracle
                ));
            }
        }
    }
}

#[test]
fn candidate_integer_addcmul_preserves_exact_scalars_and_rejects_malformed_attributes() {
    let registry = CandidateRegistry::seed().unwrap();
    let exact = (1i64 << 53) + 1;
    let inputs = fixture("i64", &[4], exact).import().unwrap();

    for (attributes, value) in [
        (vec![], 1),
        (exact.to_le_bytes().to_vec(), exact),
        ((-3i64).to_le_bytes().to_vec(), -3),
    ] {
        let outputs = registry
            .invoke(CandidateCall {
                name: "addcmul",
                version: "1.0.0",
                attributes: &attributes,
                inputs: &inputs,
            })
            .unwrap();
        assert_eq!(outputs[0].dtype().name(), "i64");
        let WorkerOutcome::Outputs(outputs) = encode_outputs(&outputs).unwrap() else {
            panic!("candidate forward outputs");
        };
        assert!(same(
            "i64",
            &outputs[0],
            &expected("i64", &[4], exact + value)
        ));
    }

    for count in [1, 7, 9, 16] {
        let Err(error) = registry.invoke(CandidateCall {
            name: "addcmul",
            version: "1.0.0",
            attributes: &vec![0; count],
            inputs: &inputs,
        }) else {
            panic!("malformed addcmul attributes must be refused");
        };
        assert_eq!(error.kind(), crate::ValidationErrorKind::Setup);
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_integer_addcmul_values_preserve_i64_scalars_and_reject_malformed_attributes() {
    use crate::worker::{CaseRequest, ProtocolLimits, probe_native_case};

    for dtype in ["i8", "u8", "i16", "i32", "i64"] {
        for shape in [&[4][..], &[0][..], &[][..]] {
            let fixture = fixture(dtype, shape, 2).encode().unwrap();
            for value in [0i64, 2, 3] {
                let request = CaseRequest::new(
                    "integer-value",
                    ("addcmul", "1.0.0"),
                    (value.to_le_bytes().to_vec(), fixture.clone()),
                );

                let WorkerOutcome::Outputs(outputs) =
                    probe_native_case(&request, ProtocolLimits::default()).unwrap()
                else {
                    panic!("native forward outputs");
                };

                assert!(
                    same(dtype, &outputs[0], &expected(dtype, shape, 2 + value)),
                    "{dtype}/{shape:?}/{value}"
                );
            }
        }
    }

    let exact = (1i64 << 53) + 1;
    let fixture = fixture("i64", &[4], exact).encode().unwrap();

    for (attributes, value) in [
        (vec![], 1),
        (exact.to_le_bytes().to_vec(), exact),
        ((-3i64).to_le_bytes().to_vec(), -3),
    ] {
        let request = CaseRequest::new(
            "exact-value",
            ("addcmul", "1.0.0"),
            (attributes, fixture.clone()),
        );

        let WorkerOutcome::Outputs(outputs) =
            probe_native_case(&request, ProtocolLimits::default()).unwrap()
        else {
            panic!("native forward outputs");
        };

        assert!(same(
            "i64",
            &outputs[0],
            &expected("i64", &[4], exact + value)
        ));
    }

    for count in [1, 7, 9, 16] {
        let request = CaseRequest::new(
            "invalid-value",
            ("addcmul", "1.0.0"),
            (vec![0; count], fixture.clone()),
        );
        assert!(probe_native_case(&request, ProtocolLimits::default()).is_err());
    }
}
