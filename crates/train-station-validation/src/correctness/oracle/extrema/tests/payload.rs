//! NaN payload/sign are outside native value parity; winner indices and finite bits are exact.
//! Candidate configuration invariance still compares the complete published bytes.

use crate::correctness::CheckStatus;
use crate::correctness::oracle::extrema::{compare_outputs, encode_values};
use crate::worker::EncodedTensor;

fn nan_words(dtype: &str) -> Vec<Vec<u8>> {
    match dtype {
        "f32" => [0x7fc1_2345u32, 0xffc4_5678, 0x7f81_2345]
            .map(|word| word.to_le_bytes().to_vec())
            .into(),
        "f64" => [
            0x7ff8_1234_5678_9abcu64,
            0xfff8_abcd_1234_5678,
            0x7ff0_1234_5678_9abc,
        ]
        .map(|word| word.to_le_bytes().to_vec())
        .into(),
        "f16" => [0x7e55u16, 0xfea5, 0x7d55]
            .map(|word| word.to_le_bytes().to_vec())
            .into(),
        "bf16" => [0x7fc5u16, 0xffe5, 0x7fa5]
            .map(|word| word.to_le_bytes().to_vec())
            .into(),
        _ => unreachable!("real floating dtype"),
    }
}

#[test]
fn extrema_nan_payload_verdict_keeps_classes_zero_signs_and_winner_indices_separate() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        let words = nan_words(dtype);
        let truth = EncodedTensor::new(vec![], words[0].clone());

        for payload in &words {
            let actual = EncodedTensor::new(vec![], payload.clone());
            assert_eq!(
                compare_outputs(&[actual], std::slice::from_ref(&truth), &[dtype]).status(),
                CheckStatus::Pass
            );
        }

        for finite in [-1.0, -0.0, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY] {
            let actual = EncodedTensor::new(vec![], encode_values(&[finite], dtype));
            assert_eq!(
                compare_outputs(&[actual], std::slice::from_ref(&truth), &[dtype]).status(),
                CheckStatus::Fail
            );
        }

        let negative = EncodedTensor::new(vec![], encode_values(&[-0.0], dtype));
        let positive = EncodedTensor::new(vec![], encode_values(&[0.0], dtype));
        assert_eq!(
            compare_outputs(&[positive], &[negative], &[dtype]).status(),
            CheckStatus::Fail
        );

        let indices = EncodedTensor::new(vec![], 1i64.to_le_bytes().to_vec());
        let fault = EncodedTensor::new(vec![], 17i64.to_le_bytes().to_vec());
        assert_eq!(
            compare_outputs(&[truth.clone(), fault], &[truth, indices], &[dtype, "i64"]).status(),
            CheckStatus::Fail
        );
    }
}

#[cfg(feature = "libtorch-reference")]
fn fixture(dtype: &str, transposed: bool) -> crate::Fixture {
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let words = nan_words(dtype);
    let width = words[0].len();

    let mut bytes = encode_values(&[2.0; 99], dtype);

    for (index, word) in [(1, 0), (17, 1), (98, 2)]
        .into_iter()
        .chain((33..66).map(|index| (index, index % 3)))
    {
        bytes[index * width..(index + 1) * width].copy_from_slice(&words[word]);
    }

    Fixture::new(
        vec![StorageBase::typed("input", dtype, (vec![3, 33], bytes))],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: if transposed { vec![33, 3] } else { vec![3, 33] },
                byte_strides: if transposed {
                    vec![width as isize, (33 * width) as isize]
                } else {
                    vec![(33 * width) as isize, width as isize]
                },
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: None,
                view_recipe: if transposed {
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                } else {
                    ViewRecipe::Identity
                },
            },
        )],
    )
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn extrema_payload_fixtures_match_native_classes_and_first_nan_indices_on_each_isa() {
    use train_station::ReduceOptions;

    use crate::correctness::oracle::tests::test_support::{Threading, isas};
    use crate::worker::process::encode_tensor_bytes;
    use crate::worker::{
        CandidateCall, CandidateRegistry, CaseRequest, ProtocolLimits, WorkerOutcome,
        probe_native_case,
    };

    let registry = CandidateRegistry::seed().unwrap();
    let mut checked = 0;

    for dtype in ["f32", "f64", "f16", "bf16"] {
        for transposed in [false, true] {
            let fixture = fixture(dtype, transposed);
            for operation in ["min", "max", "min_dim", "max_dim", "min_all", "max_all"] {
                let full = operation.ends_with("_all");
                let paired = operation.ends_with("_dim");

                let attributes = if full {
                    vec![]
                } else {
                    ReduceOptions::new([if transposed { 0isize } else { -1 }], false).encode()
                };
                let shape = if full { vec![] } else { vec![3] };

                let mut truth = vec![EncodedTensor::new(
                    shape.clone(),
                    nan_words(dtype)[0].repeat(if full { 1 } else { 3 }),
                )];
                let mut dtypes = vec![dtype];
                if paired {
                    truth.push(EncodedTensor::new(
                        shape,
                        [1i64, 0, 32]
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect(),
                    ));
                    dtypes.push("i64");
                }

                let request = CaseRequest::new(
                    "extrema-nan-payload",
                    (operation, "1.0.0"),
                    (attributes.clone(), fixture.encode().unwrap()),
                );

                let WorkerOutcome::Outputs(native) =
                    probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
                else {
                    panic!("native extrema must return forward outputs")
                };

                assert_eq!(
                    compare_outputs(&native, &truth, &dtypes).status(),
                    CheckStatus::Pass,
                    "{dtype}/{operation}/{transposed}: {native:?}"
                );

                let mut baseline = None;
                for (isa, runtime) in isas(Threading::CallerOnly) {
                    let actual = runtime.enter(|| {
                        registry
                            .invoke(CandidateCall {
                                name: operation,
                                version: "1.0.0",
                                attributes: &attributes,
                                inputs: &fixture.import().unwrap(),
                            })
                            .unwrap()
                            .iter()
                            .map(|tensor| {
                                EncodedTensor::new(
                                    tensor.shape().iter().map(|&extent| extent as u64).collect(),
                                    encode_tensor_bytes(tensor).unwrap(),
                                )
                            })
                            .collect::<Vec<_>>()
                    });
                    assert_eq!(
                        compare_outputs(&actual, &truth, &dtypes).status(),
                        CheckStatus::Pass,
                        "{dtype}/{operation}/{isa}/{transposed}: {actual:?}"
                    );

                    if let Some(expected) = &baseline {
                        assert_eq!(
                            &actual, expected,
                            "candidate payload invariance {dtype}/{operation}/{isa}/{transposed}"
                        );
                    } else {
                        baseline = Some(actual);
                    }
                }

                checked += 1;
            }
        }
    }

    assert_eq!(checked, 48);
}
