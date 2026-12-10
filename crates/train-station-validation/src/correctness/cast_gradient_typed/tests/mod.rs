//! The table, the oracle and the judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives (an independent
//! cross-check: the oracle never calls the core), and the executor routing.
pub(super) mod bf16;
pub(super) mod bf16_faults;
pub(super) mod c128;
pub(super) mod c128_faults;
pub(super) mod c64;
pub(super) mod c64_faults;
pub(super) mod f16;
pub(super) mod f64;
pub(super) mod faults;
pub(super) mod native_bf16;
pub(super) mod native_c128;
pub(super) mod native_c64;
pub(super) mod simd;
pub(super) mod tests_native;

use std::collections::BTreeSet;

use train_station::{BF16_DTYPE, BackwardOptions, C64, C128, ErrorKind, F16_DTYPE, Tensor};

use super::oracle::{BFLOAT16, BINARY16, leaf_gradient};
use super::scenarios::{DETACHED, DIFFERENTIABLE, scenarios};
use super::seeds::seed_case;
use super::{CastGradientScenario, Expected, Seed, Source, View, named};
use crate::ValidationError;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::process::encode_outputs;
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, GradSlot, IsolatedWorker, PreparedCase,
    PreparedHeader, ProtocolLimits, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};

fn failure(error: &ValidationError) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: error.kind(),
        message: error.message().to_string(),
        operation_kind: error.operation_kind(),
        mutation_atomic: error.mutation_atomic(),
    }
}

fn refusal(error: train_station::TensorError) -> WorkerOutcome {
    failure(&ValidationError::operation(error.kind(), error.to_string()))
}

/// The cotangent tensor a candidate worker builds from the request's wire bytes.
fn wire_seed(scenario: &CastGradientScenario, output: &Tensor) -> Tensor {
    let wire = scenario.seed_encoded();
    let shape: Vec<usize> = wire.shape().iter().map(|&extent| extent as usize).collect();
    let bytes = wire.bytes();
    let flat = match output.dtype().identity().name {
        "c64" => Tensor::from_iter(
            bytes.as_chunks::<8>().0.iter().map(|pair| {
                C64::new(
                    f32::from_le_bytes(pair[..4].try_into().unwrap()),
                    f32::from_le_bytes(pair[4..].try_into().unwrap()),
                )
            }),
            &shape,
        ),
        "c128" => Tensor::from_iter(
            bytes.as_chunks::<16>().0.iter().map(|pair| {
                C128::new(
                    f64::from_le_bytes(pair[..8].try_into().unwrap()),
                    f64::from_le_bytes(pair[8..].try_into().unwrap()),
                )
            }),
            &shape,
        ),
        "f64" => Tensor::from_iter(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|lane| f64::from_le_bytes(*lane)),
            &shape,
        ),
        _ => Tensor::from_iter(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|lane| f32::from_le_bytes(*lane)),
            &shape,
        ),
    }
    .unwrap();

    match output.dtype().identity().name {
        "f16" => flat.cast(&F16_DTYPE).unwrap(),
        "bf16" => flat.cast(&BF16_DTYPE).unwrap(),
        _ => flat,
    }
}

/// What the library does for the scenario's request, through the candidate registry.
pub(super) fn library(scenario: &CastGradientScenario) -> WorkerOutcome {
    let fixture = scenario.source().fixture().unwrap();
    let attributes = scenario.attributes();
    let prepared = PreparedCase::from_fixture(
        PreparedHeader::new("probe", ("cast", "1.0.0"), attributes.clone()),
        &fixture,
        ProtocolLimits::DEFAULT,
    )
    .unwrap();
    let inputs = prepared.inputs().to_vec();

    let outputs = match CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "cast",
        version: "1.0.0",
        attributes: &attributes,
        inputs: &inputs,
    }) {
        Ok(outputs) => outputs,
        Err(error) => return failure(&error),
    };

    let encoded = match encode_outputs(&outputs) {
        Ok(WorkerOutcome::Outputs(tensors)) => tensors,
        Ok(other) => return other,
        Err(error) => return failure(&error),
    };

    let seed = wire_seed(scenario, &outputs[0]);
    if let Err(error) =
        outputs[0].backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
    {
        return refusal(error);
    }

    let leaf = prepared.leaves()[0].as_ref().unwrap();
    let grads = match leaf.grad() {
        None => vec![GradSlot::Unused],
        Some(grad) => match encode_outputs(&[grad]).unwrap() {
            WorkerOutcome::Outputs(mut tensors) => vec![GradSlot::Defined(tensors.remove(0))],
            _ => panic!("a gradient encodes"),
        },
    };

    WorkerOutcome::Checked {
        outputs: encoded,
        grads,
        paths: Vec::new(),
    }
}

pub(super) fn scenario_named(fragment: &str) -> &'static CastGradientScenario {
    scenarios()
        .iter()
        .find(|scenario| scenario.name().contains(fragment))
        .unwrap_or_else(|| panic!("no scenario {fragment}"))
}

#[test]
fn the_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();
    for scenario in scenarios() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert!(named(&scenario.name()).is_some());
    }

    let pairs: BTreeSet<(&str, &str)> = scenarios()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();
    assert_eq!(DIFFERENTIABLE.len() + DETACHED.len(), 16);

    for target in DIFFERENTIABLE.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(
                pairs.contains(&(*target, mode.name())),
                "{target} {}",
                mode.name()
            );
        }
    }

    assert_eq!(pairs.len(), 16 * 3);
    assert_eq!(names.len(), scenarios().len());
    assert!(named("cast_gradient_typed_f32_f64_exact_missing").is_none());
}

#[test]
fn the_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    let has = |fragment: &str| scenarios().iter().any(|row| row.name().contains(fragment));
    for target in DIFFERENTIABLE {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "slice",
            "expanded",
            "transposed",
            "specials",
        ] {
            assert!(
                has(&format!("f32_{target}_exact_{label}")),
                "{target} {label}"
            );
        }

        for mode in Mode::ALL {
            assert!(has(&format!("f32_{target}_{}_specials", mode.name())));
        }
    }

    for label in ["empty", "empty_matrix"] {
        assert!(has(&format!("f32_f16_exact_{label}")));
        assert!(
            !has(&format!("f32_f64_exact_{label}")),
            "empty F64 has no wire dtype"
        );
    }

    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios()
            .iter()
            .filter(|row| row.target() == target)
            .filter_map(|row| match row.expected() {
                Expected::Refused(kind) => Some(*kind),
                Expected::Gradient { .. } => None,
            })
            .collect();
        assert!(classes.contains(&ErrorKind::Gradient), "{target}");
        assert!(classes.contains(&ErrorKind::Execution), "{target}");
    }

    // 5 targets x (3 specials + 6 layouts) + 4 x 2 empties + the C128 rounded real part
    // + 11 detached targets x 3 modes x 6 vectors.
    assert_eq!(scenarios().len(), 5 * 9 + 4 * 2 + 1 + 11 * 3 * 6);
}

#[test]
fn the_oracle_matches_literal_fixtures() {
    assert_eq!(BINARY16.decode(0x3c00), 1.0);
    assert_eq!(BINARY16.decode(0x7bff), 65504.0);
    assert_eq!(BINARY16.decode(0x0001), 2f32.powi(-24));
    assert_eq!(BINARY16.decode(0xfc00), f32::NEG_INFINITY);
    assert!(BINARY16.decode(0x7c01).is_nan());
    assert_eq!(BFLOAT16.decode(0x3f80), 1.0);
    assert_eq!(BFLOAT16.decode(0x7f7f), f32::from_bits(0x7f7f_0000));
    assert_eq!(BINARY16.encode_exact(-0.25), 0xb400);
    assert_eq!(BFLOAT16.encode_exact(1.5), 0x3fc0);

    for value in [0.25f32, -0.75, 1.0, 65504.0, 2f32.powi(-24), -0.0] {
        assert_eq!(
            BINARY16.decode(BINARY16.encode_exact(value)).to_bits(),
            value.to_bits()
        );
    }
}

fn leaf(shape: &[usize], view: View, lanes: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let source = Source::f32(shape, view, &vec![0; shape.iter().product()]);

    leaf_gradient(&source, lanes)
}

#[test]
fn the_leaf_scatter_matches_hand_computed_layouts() {
    let lanes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(
        leaf(&[6], View::Identity, &lanes),
        (vec![6], lanes.to_vec())
    );
    assert_eq!(
        leaf(&[2], View::Offset(2), &lanes[..2]),
        (vec![4], vec![0.0, 0.0, 1.0, 2.0])
    );
    // The [3, 2] result [[1, 2], [3, 4], [5, 6]] of a transposed [2, 3] leaf.
    assert_eq!(
        leaf(&[3, 2], View::Transposed, &lanes),
        (vec![2, 3], vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0])
    );
    // A [3, 1] leaf expanded to [3, 2] sums each row; a leading axis sums the planes too.
    assert_eq!(
        leaf(&[3, 1], View::Expanded(&[3, 2]), &lanes),
        (vec![3, 1], vec![3.0, 7.0, 11.0])
    );
    assert_eq!(
        leaf(&[1, 3], View::Expanded(&[2, 3]), &lanes),
        (vec![1, 3], vec![5.0, 7.0, 9.0])
    );
    assert_eq!(
        leaf(&[3], View::Expanded(&[2, 3]), &lanes),
        (vec![3], vec![5.0, 7.0, 9.0])
    );
}

#[test]
fn the_detached_oracle_classes_are_pinned() {
    let class = |fragment: &str| match scenario_named(fragment).expected() {
        Expected::Refused(kind) => *kind,
        Expected::Gradient { .. } => panic!("{fragment} is differentiable"),
    };

    for target in DETACHED {
        for mode in Mode::ALL {
            let stem = format!("f32_{target}_{}", mode.name());
            assert_eq!(
                class(&format!("{stem}_clean")),
                ErrorKind::Gradient,
                "{stem}"
            );
        }

        // 0.5 is no integer and 2.0 is no Bool.
        assert_eq!(
            class(&format!("f32_{target}_exact_fraction")),
            ErrorKind::Execution
        );

        // NaN and infinity are no integer; Bool tests a nonzero value.
        let wanted = if target == "bool" {
            ErrorKind::Gradient
        } else {
            ErrorKind::Execution
        };
        assert_eq!(
            class(&format!("f32_{target}_truncate_nan")),
            wanted,
            "{target}"
        );
        assert_eq!(
            class(&format!("f32_{target}_truncate_infinity")),
            wanted,
            "{target}"
        );
    }

    // Saturation clamps -1 into an unsigned target and 3e38 into every integer below 128 bits.
    assert_eq!(class("f32_u8_saturate_negative"), ErrorKind::Gradient);
    assert_eq!(class("f32_i8_saturate_large"), ErrorKind::Gradient);
    assert_eq!(class("f32_u8_exact_negative"), ErrorKind::Execution);
    assert_eq!(class("f32_i64_exact_large"), ErrorKind::Execution);
}

#[test]
fn the_wire_names_the_target_and_mode_and_carries_the_cotangent_in_its_own_type() {
    let scenario = scenario_named("f32_c128_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 16);
    assert_eq!(request.seed().unwrap().shape(), [7]);

    for (fragment, width) in [
        ("f64_exact_vector", 8),
        ("f16_exact_vector", 4),
        ("bf16_exact_vector", 4),
        ("c64_exact_vector", 8),
    ] {
        let seed = scenario_named(&format!("f32_{fragment}")).seed_encoded();
        assert_eq!(seed.bytes().len(), 7 * width, "{fragment}");
    }

    let modes: BTreeSet<u32> = Mode::ALL.iter().map(|mode| mode.word()).collect();
    assert_eq!(modes, BTreeSet::from([0, 1, 2]));

    // A detached result carries a plain F32 seed of its shape.
    let detached = scenario_named("f32_i8_exact_clean").seed_encoded();
    assert_eq!(detached.bytes().len(), 3 * 4);
}

#[test]
fn bad_rows_are_refused() {
    let source = |shape: &[usize], view| Source::f32(shape, view, &vec![0; shape.iter().product()]);
    let seed = Seed::F16(vec![0; 2]);
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };
    assert!(
        make(source(&[3], View::Identity), seed.clone()).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F64(vec![])).is_err(),
        "empty F64"
    );

    let mut nan = source(&[2], View::Offset(1));
    nan.bits = vec![u64::from(f32::NAN.to_bits()); 2];
    assert!(make(nan, seed).is_err(), "a viewed NaN source");
    assert!(
        CastGradientScenario::detached("bad", "f64", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
    assert!(
        CastGradientScenario::detached("bad", "f32", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );
}

/// The oracle, the judge and the table equal the library on every scenario of the table.
#[test]
fn every_scenario_matches_the_library() {
    for scenario in scenarios() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios().iter().step_by(7) {
        let case = seed_case(scenario);
        let rows = cast_gradient_rows(&case, scenario, (&library(scenario), None));
        assert_eq!(rows.len(), case.checks.len());
        assert!(
            rows.iter()
                .all(|row| row.status == CheckStatus::Pass || row.kind == CheckKind::Vjp),
            "{}",
            scenario.name()
        );
        assert!(
            rows.iter()
                .all(|row| String::from_utf8_lossy(&row.evidence).contains("typed_cast_gradient="))
        );
    }

    let scenario = scenario_named("f32_f16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());
    case.attributes[4] = 1;
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
    let mut case = seed_case(scenario);
    case.scenario = "cast_gradient_typed_f32_f16_exact_unknown".to_string();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}

fn candidate_binary() -> std::path::PathBuf {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path.push("train-station-candidate");

    path
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// scenario of the table.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn cast_gradient_routing_runs_through_the_candidate_worker() {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(&candidate_binary(), configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    let mut reference = None;
    for scenario in scenarios() {
        let case = seed_case(scenario);
        let rows = crate::correctness::execute::run_case(
            (&mut worker, &mut reference),
            &case,
            (false, None),
        )
        .unwrap();
        assert_eq!(rows.len(), case.checks.len());

        // Without a reference the native check is inconclusive; the candidate's are not.
        assert!(
            rows.iter()
                .all(|row| row.status == CheckStatus::Pass || row.kind == CheckKind::Vjp),
            "{}: {:?}",
            scenario.name(),
            rows.iter()
                .map(|row| row.reason.clone())
                .collect::<Vec<_>>()
        );
    }
}
