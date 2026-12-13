//! Catalog, fault sensitivity and native acceptance of typed scatter cases.

#[cfg(feature = "libtorch-reference")]
use super::TypedScatter;
use super::{typed_cases, typed_scenarios};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn all_scatter_dtype_cells_have_fixtures_cases_and_fault_sensitive_oracles() {
    for family in ["scatter", "scatter_add"] {
        let scenarios = typed_scenarios(family);
        assert_eq!(scenarios.len(), if family == "scatter" { 127 } else { 129 });
        assert_eq!(typed_cases(family).len(), scenarios.len());

        for scenario in scenarios {
            scenario.fixture().encode().unwrap();
            let expected = scenario.forward();
            assert!(judge_outputs(std::slice::from_ref(&expected), &expected));

            let mut fault = expected.bytes().to_vec();
            fault[0] ^= 1;
            assert!(!judge_outputs(
                &[EncodedTensor::new(expected.shape().to_vec(), fault)],
                &expected
            ));

            if scenario.gradient {
                let expected = scenario.gradients();
                assert!(judge_grads(&expected, &expected));

                let mut fault = expected.clone();
                let GradSlot::Defined(value) = &fault[0] else {
                    unreachable!()
                };
                let mut bytes = value.bytes().to_vec();
                bytes[0] ^= 1;
                fault[0] = GradSlot::Defined(EncodedTensor::new(value.shape().to_vec(), bytes));
                assert!(!judge_grads(&fault, &expected));
            }
        }
    }
}

#[test]
fn bfloat16_scatter_recopy_accepts_only_observed_native_words_with_exact_lanes() {
    use crate::worker::process::encode_outputs;
    use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};

    let registry = CandidateRegistry::seed().unwrap();

    for family in ["scatter", "scatter_add"] {
        let scenario = typed_scenarios(family)
            .into_iter()
            .find(super::TypedScatter::has_bfloat16_recopy_divergence)
            .unwrap();

        assert_eq!(scenario.name(), "typed_scatter_bf16_edges_0");
        assert_eq!(
            scenario.row().kind(),
            crate::correctness::ObligationKind::WorkspaceDivergence
        );

        let expected = scenario.forward();
        let inputs = scenario.fixture().import().unwrap();
        let candidate = registry
            .invoke(CandidateCall {
                name: family,
                version: "1.0.0",
                attributes: &0i64.to_le_bytes(),
                inputs: &inputs,
            })
            .unwrap();

        let WorkerOutcome::Outputs(candidate) = encode_outputs(&candidate).unwrap() else {
            unreachable!()
        };

        assert!(judge_outputs(&candidate, &expected));

        let default_words = if family == "scatter" {
            [
                0xff80, 0xff80, 0xff80, 0xff80, 0x8000, 0x8000, 0x8000, 0x7fc0, 0x7fc0, 0x7fc0,
                0x7fc0, 0x7f80, 0x7f80, 0x7f80, 0, 0, 0,
            ]
        } else {
            [
                0xff80, 0x7fc0, 0xff80, 0x7fc0, 0, 0x8000, 0x7f80, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0,
                0x7f80, 0x7fc0, 0x7fc0, 0, 0, 0x7f80,
            ]
        };

        let encoded = |words: [u16; 17]| {
            EncodedTensor::new(
                vec![17],
                words.into_iter().flat_map(u16::to_le_bytes).collect(),
            )
        };

        let default = encoded(default_words);
        let avx2 = encoded(default_words.map(|word| if word == 0x7fc0 { 0xffff } else { word }));

        assert!(scenario.judge_native_outputs(&[default], &expected));
        assert!(scenario.judge_native_outputs(std::slice::from_ref(&avx2), &expected));
        assert!(!judge_outputs(&[avx2], &expected));

        let mut wrong_words = default_words;
        let nan_position = wrong_words.iter().position(|&word| word == 0x7fc0).unwrap();
        for wrong_word in [0x0000, 0x7f80, 0x7fc1, 0x8000, 0xffc0, 0xffff] {
            wrong_words[nan_position] = wrong_word;
            assert!(!scenario.judge_native_outputs(&[encoded(wrong_words)], &expected));
        }

        let mut wrong_words = default_words;
        let zero_position = wrong_words.iter().position(|&word| word == 0x8000).unwrap();
        wrong_words[zero_position] = 0;
        assert!(!scenario.judge_native_outputs(&[encoded(wrong_words)], &expected));

        assert!(!scenario.judge_native_outputs(
            &[EncodedTensor::new(
                vec![1, 17],
                encoded(default_words).bytes().to_vec()
            )],
            &expected
        ));
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_typed_scatter_forward_and_seeded_vjps_match_except_last_writer_divergence() {
    use crate::worker::{CaseRequest, ProtocolLimits, RunKind, WorkerOutcome};

    let mut checked = 0;
    for family in ["scatter", "scatter_add"] {
        for scenario in typed_scenarios(family)
            .into_iter()
            .filter(TypedScatter::has_reference)
        {
            let mut request = CaseRequest::new(
                scenario.name(),
                (family, "1.0.0"),
                (
                    0i64.to_le_bytes().to_vec(),
                    scenario.fixture().encode().unwrap(),
                ),
            );

            if scenario.gradient {
                request = request
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(scenario.seed());
            }

            let native =
                crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();
            let (outputs, grads) = match native {
                WorkerOutcome::Outputs(outputs) => (outputs, Vec::new()),
                WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
                other => panic!("{}: {other:?}", scenario.name()),
            };

            let expected = scenario.forward();
            assert!(
                scenario.judge_native_outputs(&outputs, &expected),
                "{} actual={outputs:?} expected={expected:?}",
                scenario.name()
            );

            if scenario.gradient && !(family == "scatter" && scenario.layout == "duplicates") {
                assert!(
                    judge_grads(&grads, &scenario.gradients()),
                    "{}",
                    scenario.name()
                );
            }

            checked += 1;
        }
    }

    assert_eq!(checked, 236);
}
