//! Tests of the F64 matrix: seeds against ledger rows, the library against the forward and
//! gradient oracles, the recorded gaps and the forced schedules.

pub(super) mod extrema;
pub(super) mod pointwise_tests;

use std::collections::{BTreeSet, HashSet};

use train_station::{BackwardOptions, F64_DTYPE, Tensor};

use super::*;
use crate::correctness::cases::SeedCase;
use crate::correctness::oracle::{
    OracleStatus, forward_targets_with, score_targets, vjp_targets_with,
};
use crate::correctness::tests::{assert_cases_match_rows, rows_of};
use crate::worker::{CandidateCall, CandidateRegistry, ProtocolLimits};

fn selected_families() -> Vec<&'static str> {
    let selected = std::env::var("TS_TEST_FAMILIES").ok();
    let families: Vec<_> = FAMILIES
        .iter()
        .copied()
        .filter(|family| {
            selected
                .as_ref()
                .is_none_or(|names| names.split(',').any(|name| name == *family))
        })
        .collect();

    assert!(
        !families.is_empty(),
        "TS_TEST_FAMILIES matched no F64 family"
    );

    families
}

/// A scenario cannot be tested without being required, or required without being tested.
#[test]
fn seed_cases_and_ledger_rows_are_the_same_set() {
    let ledger = crate::correctness::shipping_ledger();
    for family in selected_families() {
        let required = rows_of(&ledger, family, Some(row_dtype(family)));
        let cases = family_cases(family).unwrap();

        assert_cases_match_rows(family, &required, &cases);
    }
}

#[test]
fn scenario_names_and_case_ids_are_unique_per_family_and_order() {
    let mut seen = HashSet::new();
    for family in selected_families() {
        for scenario in scenarios(family) {
            assert!(
                seen.insert((family.to_string(), scenario.order, scenario.name.clone())),
                "duplicate {family} {} {}",
                scenario.order,
                scenario.name
            );
        }
    }
}

#[test]
fn every_scenario_imports_with_the_declared_dtypes_and_has_an_oracle() {
    for family in selected_families() {
        for scenario in scenarios(family) {
            let fixture = operand::fixture(&scenario.operands).unwrap();
            let tensors = fixture
                .import()
                .unwrap_or_else(|error| panic!("{family}/{}: {}", scenario.name, error.message()));

            for (operand, tensor) in scenario.operands.iter().zip(&tensors) {
                assert_eq!(
                    tensor.dtype().identity() == F64_DTYPE.identity(),
                    operand.is_wide(),
                    "{family}/{} dtype",
                    scenario.name
                );
                assert_eq!(
                    tensor.shape(),
                    operand.view_shape(),
                    "{family}/{}",
                    scenario.name
                );
            }

            let logical = logical_operands(&fixture).unwrap();
            for (operand, read) in scenario.operands.iter().zip(&logical) {
                assert_eq!(operand.logical_values().len(), read.values.len());
                for (expected, got) in operand.logical_values().iter().zip(&read.values) {
                    assert_eq!(
                        expected.to_bits(),
                        got.to_bits(),
                        "{family}/{}",
                        scenario.name
                    );
                }
            }

            if scenario.expect == Expect::Value && scenario.order == 0 {
                let expected = forward_targets_with(family, &logical, &scenario.attributes);
                assert!(
                    expected.is_some(),
                    "{family}/{} has no forward oracle",
                    scenario.name
                );
            }

            if let Some(seed) = &scenario.seed {
                let slots = vjp_targets_with(family, &logical, seed, &scenario.attributes);
                if scenario.checks == crate::correctness::edge_matrix::VJP_PARITY_CHECKS {
                    // A gradient judged against LibTorch alone: the F64 oracle declines a
                    // nonfinite gradient, and it must decline here.
                    assert!(
                        slots.is_none(),
                        "{family}/{} is a parity row but has an oracle",
                        scenario.name
                    );
                    continue;
                }

                assert!(
                    slots.is_some(),
                    "{family}/{} has no vjp oracle",
                    scenario.name
                );
                let leaves = leaf_targets(&fixture, &slots.unwrap()).unwrap();
                assert_eq!(leaves.len(), scenario.operands.len());
                assert!(
                    leaves.iter().any(Option::is_some),
                    "{family}/{} tracks nothing",
                    scenario.name
                );
            }
        }
    }
}

fn candidate_forward(case: &SeedCase) -> Result<Vec<Tensor>, crate::ValidationError> {
    let registry = CandidateRegistry::seed().unwrap();
    let imported = case
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    registry.invoke(CandidateCall {
        name: case.contract.name(),
        version: case.contract.semantic_version(),
        attributes: &case.attributes,
        inputs: &imported.inputs,
    })
}

fn bytes_of(tensor: &Tensor) -> Vec<u8> {
    if tensor.dtype().identity() == F64_DTYPE.identity() {
        tensor
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    } else {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}

/// The library under test satisfies the independent oracle on every forward scenario (default
/// dispatch, in process); the worker runs add the reference, every ISA and every schedule.
#[test]
fn the_library_satisfies_the_oracle_on_every_forward_scenario() {
    for family in selected_families() {
        for case in family_cases(family).unwrap() {
            if case.derivative_order != 0 || case.checks == DISPATCH_CHECKS {
                continue;
            }

            if case.expected_error {
                // A content-fallible failure surfaces when the output is realized.
                let error = candidate_forward(&case)
                    .and_then(|outputs| {
                        outputs[0]
                            .to_vec::<f64>()
                            .map(|_| Vec::<Tensor>::new())
                            .map_err(crate::contract::operation_error)
                    })
                    .err()
                    .unwrap_or_else(|| panic!("{} must fail", case.case_id));
                assert_eq!(
                    error.operation_kind(),
                    case.expected_error_kind,
                    "{}",
                    case.case_id
                );
                continue;
            }

            let outputs = candidate_forward(&case)
                .unwrap_or_else(|error| panic!("{}: {}", case.case_id, error.message()));
            let logical = logical_operands(&case.fixture).unwrap();
            let expected = forward_targets_with(family, &logical, &case.attributes).unwrap();
            let score = score_targets(&expected.targets, &bytes_of(&outputs[0]), expected.narrow);

            assert_eq!(
                score.status,
                OracleStatus::Pass,
                "{}: {:?}",
                case.case_id,
                score.reason
            );
        }
    }
}

/// Every gradient scenario matches the double-double expectation on the storage leaves.
#[test]
fn the_library_satisfies_the_gradient_oracle_on_every_vjp_scenario() {
    for family in selected_families() {
        for case in family_cases(family).unwrap() {
            let Some(seed) = &case.seed_wide else {
                continue;
            };

            // A gradient judged against LibTorch alone carries no oracle check.
            if !case
                .checks
                .contains(&crate::correctness::CheckKind::GradientOracle)
            {
                continue;
            }

            let imported = case
                .fixture
                .import_tracked(ProtocolLimits::DEFAULT)
                .unwrap();
            let registry = CandidateRegistry::seed().unwrap();
            let outputs = registry
                .invoke(CandidateCall {
                    name: case.contract.name(),
                    version: case.contract.semantic_version(),
                    attributes: &case.attributes,
                    inputs: &imported.inputs,
                })
                .unwrap();
            let shape = outputs[0].shape().to_vec();
            // An F32 output (a narrowing cast, or an F32 vector with an F64 scalar) has an F32 seed.
            let seed_tensor =
                if outputs[0].dtype().identity() == train_station::F32_DTYPE.identity() {
                    Tensor::from_iter(seed.iter().map(|value| *value as f32), &shape).unwrap()
                } else {
                    Tensor::from_iter(seed.iter().copied(), &shape).unwrap()
                };

            outputs[0]
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed_tensor)
                        .with_retain(false),
                )
                .unwrap_or_else(|error| panic!("{}: {error}", case.case_id));

            let logical = logical_operands(&case.fixture).unwrap();
            let slots = vjp_targets_with(family, &logical, seed, &case.attributes).unwrap();
            let leaves = leaf_targets(&case.fixture, &slots).unwrap();
            for (index, expected) in leaves.iter().enumerate() {
                let Some(expected) = expected else {
                    continue;
                };
                let leaf = imported.leaves[index].as_ref().expect("tracked leaf");
                let grad = leaf
                    .grad()
                    .unwrap_or_else(|| panic!("{} slot {index}: no gradient", case.case_id));
                assert_eq!(
                    grad.shape(),
                    expected.shape.as_slice(),
                    "{} slot {index}",
                    case.case_id
                );

                let score = score_targets(&expected.targets, &bytes_of(&grad), expected.narrow);
                assert_eq!(
                    score.status,
                    OracleStatus::Pass,
                    "{} slot {index}: {:?}",
                    case.case_id,
                    score.reason
                );
            }
        }
    }
}

/// The catalog and named public compositions leave no unimplemented F64 operation.
#[test]
fn implemented_f64_operations_leave_no_stale_gaps() {
    let gaps = unsupported_operations();
    let rows: BTreeSet<String> = crate::correctness::shipping_ledger()
        .rows()
        .iter()
        .filter(|row| row.family() == GAP_FAMILY)
        .map(|row| row.path().to_string())
        .collect();
    assert_eq!(gaps.iter().cloned().collect::<BTreeSet<_>>(), rows);
    assert!(rows.is_empty(), "unimplemented F64 operations: {rows:?}");

    let runtime = train_station::default_runtime().unwrap();
    for name in [
        "fill",
        "scatter",
        "scatter_add",
        "where_cond",
        "conv1d",
        "conv2d",
        "add",
        "matmul",
        "sum",
        "sum_dims",
        "mean",
        "product",
        "bmm",
        "linear",
        "gather",
        "index_select",
    ] {
        let operation = runtime
            .catalog()
            .operations()
            .iter()
            .find(|operation| operation.identity().name == name)
            .unwrap();
        assert!(
            operation.domain().dtypes.permits(F64_DTYPE.identity()),
            "{name}"
        );
        assert!(!rows.contains(name), "{name} runs on F64");
    }

    for name in [
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "div_trunc",
        "fmod",
        "remainder",
    ] {
        assert!(!rows.contains(name), "{name} runs on F64");
    }

    assert!(
        !rows.contains("all")
            && !rows.contains("pow_tangents")
            && !rows.contains("floor_quotient")
            && !rows.contains("scaled_dot_product_attention")
    );
}

/// The forced-path lists for each family come from the F64 kernels, not the F32 ones.
#[test]
fn force_configs_name_the_f64_kernels_and_their_schedules() {
    for family in selected_families() {
        let cases = family_cases(family).unwrap();
        if family == "scaled_dot_product_attention_f64" {
            let case = cases.iter().find(|case| case.scenario == "tail").unwrap();
            let configs = force_configs(family, &case.fixture, &case.attributes, 4).unwrap();
            assert!(!configs.is_empty());
            assert!(
                configs
                    .iter()
                    .all(|config| config.name.starts_with("attention_softmax_cpu_"))
            );
            assert!(configs.iter().any(|config| config.configuration.is_some()));
            continue;
        }
        if family == "cross_entropy_f64" {
            let case = cases.iter().find(|case| case.scenario == "tail").unwrap();
            let configs = force_configs(family, &case.fixture, &case.attributes, 4).unwrap();
            assert!(!configs.is_empty());
            assert!(
                configs
                    .iter()
                    .all(|config| config.name.starts_with("cross_entropy_cpu_"))
            );
            assert!(configs.iter().any(|config| config.configuration.is_some()));
            continue;
        }
        if matches!(family, "layer_norm_f64" | "rms_norm_f64") {
            // Core multi-output tests own these private kernels' concrete schedules.
            let case = cases.iter().find(|case| case.scenario == "tail").unwrap();
            let configs = force_configs(family, &case.fixture, &case.attributes, 4).unwrap();
            let prefix = family.strip_suffix("_f64").unwrap();
            let names: BTreeSet<_> = configs.iter().map(|config| config.name.clone()).collect();
            let expected = ["", "_sse", "_avx2", "_avx512"]
                .map(|suffix| format!("{prefix}_cpu_typed{suffix}"))
                .into_iter()
                .collect();
            assert_eq!(names, expected, "{family}");
            continue;
        }

        let case = cases
            .iter()
            .find(|case| {
                matches!(
                    case.scenario.as_str(),
                    "contiguous" | "matrix" | "full_reduce" | "width_33"
                )
            })
            .expect("a plain case");
        let configs = force_configs(family, &case.fixture, &case.attributes, 4).unwrap();
        assert!(!configs.is_empty(), "{family}");
        assert!(
            configs.iter().all(|config| config.name.contains("_f64_")
                || (family == "pow_scalar_f64"
                    && config.name.starts_with("pow_scalar_float_cpu_"))
                || (family == "bmm_f64" && config.name.starts_with("bmm_cpu_"))
                || (family == "linear_f64" && config.name.starts_with("linear_cpu_"))
                || (family == "var_f64" && config.name.starts_with("var_cpu_"))
                || (family == "std_f64" && config.name.starts_with("std_cpu_"))
                || (family == "norm_f64" && config.name.starts_with("norm_cpu_"))
                || (family == "logsumexp_f64" && config.name.starts_with("logsumexp_cpu_"))
                || (family == "softmax_f64" && config.name.starts_with("softmax_cpu_"))
                || (family == "log_softmax_f64" && config.name.starts_with("log_softmax_cpu_"))),
            "{family}: {configs:?}"
        );

        if !matches!(family, "copy_f64") {
            assert!(
                configs.iter().any(|config| config.configuration.is_some()),
                "{family}"
            );
        }
    }
}

/// Every schedule the enumeration lists is one the kernel accepts for that fixture, so the
/// worker-side forced runs never report an ineligible configuration.
#[test]
fn every_listed_schedule_is_eligible_for_its_fixture() {
    for family in selected_families() {
        for case in family_cases(family).unwrap() {
            if case.expected_error
                || case.derivative_order != 0
                || case.checks == DISPATCH_CHECKS
                || !forces_each_path(family, &case.scenario)
            {
                continue;
            }
            for config in force_configs(family, &case.fixture, &case.attributes, 4).unwrap() {
                let (Some(configuration), Some(workers), true) =
                    (&config.configuration, config.workers, config.available)
                else {
                    continue;
                };

                // Teams exist only in a build with the `parallel` feature.
                if workers > 1 && !cfg!(feature = "parallel") {
                    continue;
                }

                let runtime = train_station::Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .install(train_station::BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(train_station::kernel::DispatchMode::force_schedule(
                        (&config.name, &config.version),
                        (configuration, workers),
                    ))
                    .build()
                    .unwrap();

                let outcome = runtime.enter(|| {
                    let imported = case
                        .fixture
                        .import_tracked(ProtocolLimits::DEFAULT)
                        .unwrap();
                    let registry = CandidateRegistry::seed().unwrap();
                    registry
                        .invoke(CandidateCall {
                            name: case.contract.name(),
                            version: case.contract.semantic_version(),
                            attributes: &case.attributes,
                            inputs: &imported.inputs,
                        })
                        .and_then(|outputs| {
                            let output = &outputs[0];
                            if output.dtype().identity() == F64_DTYPE.identity() {
                                output.to_vec::<f64>()
                            } else {
                                output
                                    .to_vec::<f32>()
                                    .map(|values| values.into_iter().map(f64::from).collect())
                            }
                            .map_err(crate::contract::operation_error)
                        })
                });

                if let Err(error) = outcome {
                    panic!(
                        "{} forced {}:{configuration}:w{workers}: {}",
                        case.case_id,
                        config.name,
                        error.message()
                    );
                }
            }
        }
    }
}
