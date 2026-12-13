//! The parity row obligations have independent runtime witnesses and sensitive judges.

use std::collections::BTreeSet;
use std::io::Write;

use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime};

use crate::correctness::parity_rows::fixtures::scenarios;
use crate::correctness::parity_rows::scenario::Scenario;
#[cfg(feature = "libtorch-reference")]
use crate::correctness::parity_rows::scenario::Values;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{
    CandidateCall, CandidateRegistry, EncodedTensor, GradSlot, ProtocolLimits, WorkerOutcome,
};

const FAMILIES: [&str; 12] = [
    "mean",
    "product",
    "sum_dims",
    "logaddexp",
    "logsumexp",
    "var",
    "std",
    "norm",
    "bmm",
    "linear",
    "conv1d",
    "conv2d",
];

fn encoded(tensor: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn candidate(scenario: &Scenario) -> WorkerOutcome {
    let fixture = scenario
        .fixture()
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: scenario.family,
            version: "1.0.0",
            attributes: &scenario.attributes,
            inputs: &fixture.inputs,
        })
        .unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].dtype().name(), scenario.output_dtype);

    if scenario.gradient {
        outputs[0]
            .backward_with(BackwardOptions::new().with_seed(scenario.seed_tensor()))
            .unwrap();
    }

    let grads = if scenario.gradient {
        fixture
            .leaves
            .iter()
            .map(|leaf| {
                let leaf = leaf.as_ref().expect("every parity row input is requested");
                let gradient = leaf.grad().expect("requested seeded gradient");
                assert_eq!(gradient.dtype(), leaf.dtype());
                GradSlot::Defined(encoded(&gradient))
            })
            .collect()
    } else {
        Vec::new()
    };

    WorkerOutcome::Checked {
        outputs: outputs.iter().map(encoded).collect(),
        grads,
        paths: Vec::new(),
    }
}

#[test]
fn every_answered_obligation_has_three_distinct_source_bound_cases() {
    let mut rows = Vec::new();
    super::push(&mut rows);

    let cases: Vec<_> = FAMILIES.into_iter().flat_map(super::cases).collect();

    let required: BTreeSet<_> = rows
        .iter()
        .filter(|row| row.kind().is_required())
        .map(|row| row.id().to_string())
        .collect();

    let covered: BTreeSet<_> = cases
        .iter()
        .flat_map(|case| case.obligation_ids.iter().cloned())
        .collect();

    assert_eq!(rows.len(), 60);
    assert_eq!(
        rows.iter()
            .filter(|row| row.scenario() == "answered")
            .count(),
        44
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row.kind() == crate::correctness::ObligationKind::ReferenceGap)
            .count(),
        8
    );
    assert_eq!(cases.len(), 294);
    assert_eq!(required, covered);
    assert_eq!(
        cases
            .iter()
            .map(|case| &case.case_id)
            .collect::<BTreeSet<_>>()
            .len(),
        294
    );

    for row in &rows {
        let matched: Vec<_> = cases
            .iter()
            .filter(|case| case.obligation_ids == [row.id()])
            .collect();

        let expected = if !row.kind().is_required() {
            0
        } else if row.scenario() == "shape_dilation" {
            1
        } else if matches!(row.family(), "conv1d" | "conv2d") && row.dtype() != "i64" {
            7
        } else if matches!(row.family(), "conv1d" | "conv2d") {
            8
        } else if matches!(row.family(), "var" | "std" | "norm" | "logsumexp") {
            10
        } else {
            3
        };

        assert_eq!(matched.len(), expected, "{}", row.id());

        for left in 0..matched.len() {
            for right in left + 1..matched.len() {
                assert_ne!(
                    matched[left].fixture,
                    matched[right].fixture,
                    "{}",
                    row.id()
                );
            }
        }
    }

    for case in cases {
        assert_eq!(case.path, "s17_90");
        assert!(matches!(
            case.scenario.as_str(),
            "answered" | "shape_dilation"
        ));
        assert!(
            case.checks
                .contains(&crate::correctness::CheckKind::CanonicalInvariance)
        );
    }
}

#[test]
fn answered_cells_match_independent_values_and_seeded_gradients_and_reject_faults() {
    let mut checked = 0;

    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for family in FAMILIES {
                for scenario in scenarios(family) {
                    writeln!(
                        std::io::stderr().lock(),
                        "parity row candidate {} {} order{} {}",
                        scenario.family,
                        scenario.dtype,
                        u32::from(scenario.gradient),
                        scenario.fixture_name
                    )
                    .expect("write parity case diagnostic");

                    let outcome = candidate(&scenario);
                    assert!(
                        scenario.accepts(&outcome),
                        "{} {} order{} {}: {outcome:?}",
                        scenario.family,
                        scenario.dtype,
                        u32::from(scenario.gradient),
                        scenario.fixture_name
                    );

                    check_faults(&scenario, outcome);
                    checked += 1;
                }
            }
        });
    }

    assert_eq!(checked, 588);
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn answered_cells_native_forward_and_seeded_vjp_match_independent_expectations() {
    let mut checked = 0;

    for family in FAMILIES {
        for scenario in scenarios(family) {
            let case = scenario.case();

            let mut request = crate::worker::CaseRequest::new(
                &case.case_id,
                (case.contract.name(), case.contract.semantic_version()),
                (case.attributes.clone(), case.fixture.encode().unwrap()),
            );

            if scenario.gradient {
                request = request
                    .with_run_kind(crate::worker::RunKind::Vjp)
                    .with_seed(scenario.seed());
            }

            let native = crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT);

            if scenario.native_refusal().is_some() {
                let error = native.unwrap_err();
                assert_eq!(error.kind(), crate::ValidationErrorKind::Operation);
                assert_eq!(
                    error.operation_kind(),
                    Some(train_station::ErrorKind::Shape)
                );
                assert!(
                    scenario.accepts_native_refusal(error.message()),
                    "{}: {error:?}",
                    case.case_id
                );
            } else {
                let native = native
                    .unwrap_or_else(|error| panic!("{} native error: {error:?}", case.case_id));
                assert!(scenario.accepts(&native), "{}: {native:?}", case.case_id);
            }

            checked += 1;
        }
    }

    assert_eq!(checked, 294);
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn nonreal_logsumexp_native_and_candidate_vjps_match_component_oracle() {
    for dtype in ["c64", "c128"] {
        let mut scenario = scenarios("logsumexp")
            .into_iter()
            .find(|scenario| scenario.dtype == dtype && scenario.gradient)
            .unwrap();
        scenario.fixture_name = "nonreal_vjp";
        scenario.inputs = vec![Values::new(
            &[2, 2],
            &[
                (0.0, 0.0),
                (0.0, std::f64::consts::FRAC_PI_2),
                (0.0, 0.0),
                (0.0, -std::f64::consts::FRAC_PI_2),
            ],
        )];
        // The sums are 1±i; the conjugated weights are (1+i)/2 and (1-i)/2.
        scenario.output = Values::new(
            &[2],
            &[
                (0.5 * std::f64::consts::LN_2, std::f64::consts::FRAC_PI_4),
                (0.5 * std::f64::consts::LN_2, -std::f64::consts::FRAC_PI_4),
            ],
        );
        scenario.seed = Values::new(&[2], &[(0.5, -0.75), (-1.25, 0.25)]);
        scenario.gradients = vec![Values::new(
            &[2, 2],
            &[
                (0.625, -0.125),
                (-0.125, -0.625),
                (-0.5, 0.75),
                (-0.75, -0.5),
            ],
        )];

        let case = scenario.case();
        let request = crate::worker::CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes, case.fixture.encode().unwrap()),
        )
        .with_run_kind(crate::worker::RunKind::Vjp)
        .with_seed(scenario.seed());

        let native = crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();

        for outcome in [candidate(&scenario), native] {
            let WorkerOutcome::Checked { outputs, grads, .. } = outcome else {
                panic!("{dtype}: {outcome:?}");
            };
            let [output] = outputs.as_slice() else {
                panic!("one logsumexp output");
            };
            let [GradSlot::Defined(gradient)] = grads.as_slice() else {
                panic!("one requested logsumexp gradient");
            };

            assert!(
                components_match(dtype, output, &scenario.output),
                "{dtype}: {output:?}"
            );
            assert!(
                components_match(dtype, gradient, &scenario.gradients[0]),
                "{dtype}: {gradient:?}"
            );
        }
    }
}

#[cfg(feature = "libtorch-reference")]
fn components_match(dtype: &str, actual: &EncodedTensor, expected: &Values) -> bool {
    let encoded = expected.encoded(dtype);

    if actual.shape() != encoded.shape() || actual.bytes().len() != encoded.bytes().len() {
        return false;
    }

    let (width, epsilon) = if dtype == "c64" {
        (4, f32::EPSILON as f64)
    } else {
        (8, f64::EPSILON)
    };

    actual
        .bytes()
        .chunks_exact(width)
        .zip(
            expected
                .values
                .iter()
                .flat_map(|&(real, imag)| [real, imag]),
        )
        .all(|(bytes, expected)| {
            let actual = if width == 4 {
                f32::from_le_bytes(bytes.try_into().unwrap()) as f64
            } else {
                f64::from_le_bytes(bytes.try_into().unwrap())
            };
            // Include π/2 input rounding and the small log/exp/complex-product chain.
            (actual - expected).abs() <= 16.0 * epsilon * expected.abs().max(0.125)
        })
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn answered_cells_controller_checks_native_oracles_actual_paths_and_invariance() {
    use crate::correctness::{CheckKind, CheckStatus};
    use crate::worker::WorkerRole;

    let mut candidate = open_worker(WorkerRole::Candidate);
    let mut reference = open_worker(WorkerRole::Reference);
    let mut checked = 0;
    let mut checks = 0;

    for family in FAMILIES {
        for case in super::cases(family) {
            let rows = super::execute((&mut candidate, Some(&mut reference)), &case, true)
                .unwrap_or_else(|error| panic!("{}: {error:?}", case.case_id));
            assert_eq!(rows.len(), case.checks.len());

            for kind in [CheckKind::Dispatch, CheckKind::CanonicalInvariance] {
                assert_eq!(rows.iter().filter(|row| row.kind == kind).count(), 1);
            }

            for row in &rows {
                assert_eq!(
                    row.status,
                    CheckStatus::Pass,
                    "{} {:?}: {:?}; {}",
                    case.case_id,
                    row.kind,
                    row.reason,
                    String::from_utf8_lossy(&row.evidence)
                );
            }

            checked += 1;
            checks += rows.len();
        }
    }

    candidate.shutdown().unwrap();
    reference.shutdown().unwrap();

    assert_eq!(checked, 294);
    assert_eq!(checks, 1470);
}

#[test]
fn each_fixture_identity_selects_its_own_seed() {
    let mut checked = 0;

    for family in FAMILIES {
        for scenario in scenarios(family) {
            let case = scenario.case();
            assert_eq!(
                super::seed_for(&case),
                scenario.gradient.then(|| scenario.seed()),
                "{}",
                case.case_id
            );
            checked += 1;
        }
    }

    assert_eq!(checked, 294);
}

#[cfg(feature = "libtorch-reference")]
fn open_worker(role: crate::worker::WorkerRole) -> crate::worker::IsolatedWorker {
    use crate::worker::{
        BackendKind, IsolatedWorker, WorkerConfiguration, WorkerRole, WorkerSettings,
    };

    let (variable, binary) = if role == WorkerRole::Candidate {
        ("TRAIN_STATION_CANDIDATE", "train-station-candidate")
    } else {
        ("TRAIN_STATION_REFERENCE", "train-station-reference")
    };

    let path = std::env::var_os(variable)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let mut path = std::env::current_exe().expect("unit executable");
            path.pop();
            path.pop();
            path.join(binary)
        });

    let config = WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
    let mut worker = IsolatedWorker::spawn(&path, config).unwrap();
    worker.handshake(role).unwrap();

    worker
}

fn corrupt(dtype: &str, tensor: &EncodedTensor) -> EncodedTensor {
    let mut bytes = tensor.bytes().to_vec();

    match dtype {
        "f64" | "c128" => {
            let original = f64::from_le_bytes(bytes[..8].try_into().unwrap());
            let value = if original.is_finite() {
                original + 64.0
            } else {
                0.0
            };

            bytes[..8].copy_from_slice(&value.to_le_bytes());
        }
        "f32" | "c64" => {
            let original = f32::from_le_bytes(bytes[..4].try_into().unwrap());
            let value = if original.is_finite() {
                original + 64.0
            } else {
                0.0
            };

            bytes[..4].copy_from_slice(&value.to_le_bytes());
        }
        _ => bytes[0] ^= 0x40,
    }

    EncodedTensor::new(tensor.shape().to_vec(), bytes)
}

fn check_faults(scenario: &Scenario, outcome: WorkerOutcome) {
    let WorkerOutcome::Checked { outputs, grads, .. } = outcome else {
        unreachable!()
    };

    if !outputs[0].bytes().is_empty() {
        let mut wrong = outputs.clone();
        wrong[0] = corrupt(scenario.output_dtype, &wrong[0]);
        assert!(!scenario.accepts(&WorkerOutcome::Checked {
            outputs: wrong,
            grads: grads.clone(),
            paths: Vec::new()
        }));
    }

    let mut wrong = outputs.clone();
    wrong[0] = EncodedTensor::new(vec![999], wrong[0].bytes().to_vec());
    assert!(!scenario.accepts(&WorkerOutcome::Checked {
        outputs: wrong,
        grads: grads.clone(),
        paths: Vec::new()
    }));

    if scenario.gradient {
        assert!(!scenario.accepts_gradients(&[]));
        for slot in 0..grads.len() {
            let mut wrong = grads.clone();
            let GradSlot::Defined(tensor) = &grads[slot] else {
                panic!("requested slot");
            };

            if !tensor.bytes().is_empty() {
                wrong[slot] = GradSlot::Defined(corrupt(scenario.dtype, tensor));
                assert!(
                    !scenario.accepts_gradients(&wrong),
                    "{} {} corrupted slot{slot}",
                    scenario.family,
                    scenario.dtype
                );
            }

            wrong[slot] = GradSlot::Defined(EncodedTensor::new(vec![999], tensor.bytes().to_vec()));
            assert!(
                !scenario.accepts_gradients(&wrong),
                "{} {} wrong shape in slot{slot}",
                scenario.family,
                scenario.dtype
            );

            wrong[slot] = GradSlot::Unused;
            assert!(!scenario.accepts_gradients(&wrong));
        }
    }
}
