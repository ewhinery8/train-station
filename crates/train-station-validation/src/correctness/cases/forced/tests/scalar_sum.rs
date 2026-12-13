//! Public all-axis delegation keeps the scalar baseline without invented SumDims dispatch.

use super::super::scalar_sum_delegates_to_sum;
use crate::correctness::CheckKind;
use crate::correctness::cases::{SeedCase, seed_cases_for};
use crate::worker::{CandidateCall, CandidateRegistry, ProtocolLimits};
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

fn run(case: &SeedCase) -> (Vec<u8>, Vec<Vec<u8>>, Vec<String>) {
    let mut builder = Runtime::builder()
        .dispatch_trace_limit(128)
        .cpu_features(CpuFeatures::detect())
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap();
    if let Some((name, version)) = &case.force_path {
        builder = builder.dispatch_mode(DispatchMode::force(name, version));
    }

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let imported = case
            .fixture
            .import_tracked(ProtocolLimits::DEFAULT)
            .unwrap();
        let output = CandidateRegistry::seed()
            .unwrap()
            .invoke(CandidateCall {
                name: "sum_dims",
                version: "1.0.0",
                attributes: &case.attributes,
                inputs: &imported.inputs,
            })
            .unwrap();
        let output_bytes = crate::worker::process::encode_tensor_bytes(&output[0]).unwrap();

        if case.derivative_order == 1 {
            let values = case.seed.as_ref().unwrap();
            let seed = if case.fixture.bases()[0].dtype() == "f16" {
                Tensor::from_slice(
                    &values
                        .iter()
                        .copied()
                        .map(F16::from_f32)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            } else {
                Tensor::from_slice(
                    &values
                        .iter()
                        .copied()
                        .map(Bf16::from_f32)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            }
            .reshape(output[0].shape())
            .unwrap();
            output[0]
                .backward_with(BackwardOptions::new().with_seed(seed))
                .unwrap();
        }

        let gradients = imported
            .leaves
            .iter()
            .filter_map(|leaf| leaf.as_ref().and_then(Tensor::grad))
            .map(|gradient| crate::worker::process::encode_tensor_bytes(&gradient).unwrap())
            .collect();

        (
            output_bytes,
            gradients,
            runtime
                .selected_paths()
                .iter()
                .map(|path| path.name.to_string())
                .collect(),
        )
    })
}

#[test]
fn half_scalar_sum_dims_keeps_baselines_and_real_axis_reductions_observe_forced_paths() {
    let baseline = seed_cases_for("sum_dims", false).unwrap();
    let expanded = seed_cases_for("sum_dims", true).unwrap();
    let scalar: Vec<_> = baseline
        .iter()
        .filter(|case| scalar_sum_delegates_to_sum(case))
        .collect();
    assert_eq!(scalar.len(), 4);

    for case in scalar {
        assert!(!case.gap && !case.expected_error && case.force_path.is_none());
        let retained: Vec<_> = expanded
            .iter()
            .filter(|row| row.force_path.is_none())
            .filter(|row| {
                row.scenario == case.scenario && row.derivative_order == case.derivative_order
            })
            .collect();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].case_id, case.case_id);
        assert_eq!(retained[0].checks, case.checks);
        assert_eq!(retained[0].obligation_ids, case.obligation_ids);

        let (output, gradients, paths) = run(case);
        let bits = if case.fixture.bases()[0].dtype() == "f16" {
            F16::from_f32(1.0).to_bits()
        } else {
            Bf16::from_f32(1.0).to_bits()
        };
        assert_eq!(output, bits.to_le_bytes());
        assert!(paths.iter().any(|path| path.starts_with("sum_cpu_")));
        assert!(!paths.iter().any(|path| path.starts_with("sum_dims_")));

        if case.derivative_order == 1 {
            assert_eq!(case.seed.as_deref(), Some([-0.5].as_slice()));
            for kind in [
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
            ] {
                assert!(case.checks.contains(&kind));
            }
            let bits = if case.fixture.bases()[0].dtype() == "f16" {
                F16::from_f32(-0.5).to_bits()
            } else {
                Bf16::from_f32(-0.5).to_bits()
            };
            assert_eq!(gradients, [bits.to_le_bytes().to_vec()]);
        } else {
            assert!(gradients.is_empty());
            for kind in [
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ] {
                assert!(case.checks.contains(&kind));
            }
        }

        // A keepdim request has a real SumDims operation, even at rank zero.
        let mut changed = case.clone();
        changed.attributes = train_station::ReduceOptions::new([], true).encode();
        assert!(!scalar_sum_delegates_to_sum(&changed));
        changed.attributes = case.attributes.clone();
        changed.scenario.push_str("_unrelated");
        assert!(!scalar_sum_delegates_to_sum(&changed));
        assert!(expanded.iter().any(|row| row.scenario == case.scenario
            && row.derivative_order == case.derivative_order
            && row.force_path.is_some()
            && !row.gap));
    }

    let mut forced_scalars = 0;
    for case in expanded
        .iter()
        .filter(|case| scalar_sum_delegates_to_sum(case))
    {
        let Some((name, version)) = &case.force_path else {
            continue;
        };
        assert!(name.starts_with("sum_cpu_"), "{}", case.case_id);
        assert_eq!(version, "1.0.0");

        if case.gap {
            continue;
        }

        assert!(case.checks.contains(&CheckKind::Dispatch));
        let (_, _, observed) = run(case);
        assert!(observed.contains(name), "{}: {observed:?}", case.case_id);

        forced_scalars += 1;
    }

    assert!(
        forced_scalars >= 4,
        "each half and derivative order forces its Sum owner"
    );

    let mut checked = 0;
    for case in expanded.iter().filter(|case| {
        matches!(
            case.scenario.as_str(),
            "half_f16_n10_reduce_heap_rank" | "half_bf16_n10_reduce_heap_rank"
        ) && case.force_path.is_some()
            && !case.gap
    }) {
        let (name, _) = case.force_path.as_ref().unwrap();
        assert!(case.checks.contains(&CheckKind::Dispatch));
        let (_, _, observed) = run(case);
        assert!(observed.contains(name), "{}: {observed:?}", case.case_id);

        checked += 1;
    }

    assert!(
        checked >= 4,
        "each half and derivative order forces a real reduction"
    );
}
