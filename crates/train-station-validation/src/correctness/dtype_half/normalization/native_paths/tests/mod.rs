use crate::correctness::dtype_half::{encode, normalization::scenarios};
use crate::correctness::{CheckStatus, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};

fn case(scenario: &crate::correctness::dtype_half::Scenario, order: u32) -> SeedCase {
    crate::correctness::dtype_half::cases("layer_norm")
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == scenario.name && case.derivative_order == order)
        .unwrap()
}

#[test]
fn exact_native_conflicts_cover_only_registered_typed_path_versions() {
    let scenario = scenarios("layer_norm", true)
        .into_iter()
        .find(|scenario| scenario.name == "half_bf16_large_constant")
        .unwrap();
    let original = case(&scenario, 0);
    for suffix in ["", "_sse", "_avx2", "_avx512"] {
        let mut case = original.clone();
        case.path = format!("layer_norm_cpu_typed{suffix}");
        case.force_path = Some((case.path.clone(), "1.0.0".into()));
        assert!(super::covers(&case, &scenario));
    }

    let mut case = original;
    case.path = "layer_norm_cpu_typed_unregistered".into();
    assert!(!super::covers(&case, &scenario));
    case.path = "layer_norm_cpu_typed".into();
    case.force_path = Some(("layer_norm_cpu_typed_unregistered".into(), "1.0.0".into()));
    assert!(!super::covers(&case, &scenario));
}

#[test]
fn native_constant_forward_conflict_keeps_independent_and_native_fault_gates() {
    let scenario = scenarios("layer_norm", true)
        .into_iter()
        .find(|scenario| scenario.name == "half_bf16_large_constant")
        .unwrap();
    let case = case(&scenario, 0);
    assert!(super::is_divergence("layer_norm", &scenario, 0));
    let observed = [
        -57344.0, -86016.0, -114688.0, -143360.0, -172032.0, -57344.0, -86016.0,
    ];
    let native = EncodedTensor::new(
        vec![2, 7],
        observed
            .iter()
            .cycle()
            .take(14)
            .flat_map(|&value| encode(value, true).to_le_bytes())
            .collect(),
    );

    assert_eq!(
        super::forward(
            &case,
            &scenario,
            (
                std::slice::from_ref(&scenario.output),
                std::slice::from_ref(&native)
            )
        )
        .status(),
        CheckStatus::Pass
    );

    let mut bytes = native.bytes().to_vec();
    bytes[0] ^= 1;
    let fault = EncodedTensor::new(vec![2, 7], bytes);
    assert_eq!(
        super::forward(
            &case,
            &scenario,
            (std::slice::from_ref(&scenario.output), &[fault])
        )
        .status(),
        CheckStatus::Fail
    );

    let fault = EncodedTensor::new(vec![2, 7], vec![0; 28]);
    assert_eq!(
        super::forward(&case, &scenario, (&[fault], &[native])).status(),
        CheckStatus::Fail
    );
}

#[test]
fn native_tail_residual_conflict_keeps_dx_parameter_and_complete_form_fault_gates() {
    let scenario = scenarios("layer_norm", true)
        .into_iter()
        .find(|scenario| scenario.name == "half_bf16_tail")
        .unwrap();
    let case = case(&scenario, 1);
    assert!(super::is_divergence("layer_norm", &scenario, 1));
    let actual: Vec<_> = scenario
        .gradients
        .iter()
        .cloned()
        .map(GradSlot::Defined)
        .collect();
    let indices = [6, 19, 32, 45, 58];
    let mut native = actual.clone();
    for form in [
        [0; 5],
        [0xb0a1, 0xb1f1, 0xb121, 0x31a1, 0x3171],
        [0x311a, 0x3267, 0x319a, 0xb21a, 0xb1e7],
    ] {
        let mut bytes = scenario.gradients[1].bytes().to_vec();
        for (index, bits) in indices.into_iter().zip(form) {
            bytes[index * 2..index * 2 + 2].copy_from_slice(&u16::to_le_bytes(bits));
        }
        native[1] = GradSlot::Defined(EncodedTensor::new(vec![65], bytes));
        assert_eq!(
            super::gradients(&case, &scenario, (&actual, &native)).0,
            CheckStatus::Pass
        );
    }

    for slot in 0..3 {
        let mut fault = actual.clone();
        let mut bytes = scenario.gradients[slot].bytes().to_vec();
        bytes[..2].copy_from_slice(&encode(100.0, true).to_le_bytes());
        fault[slot] = GradSlot::Defined(EncodedTensor::new(
            scenario.gradients[slot].shape().to_vec(),
            bytes,
        ));
        assert_eq!(
            super::gradients(&case, &scenario, (&fault, &native)).0,
            CheckStatus::Fail
        );
    }

    for first_word in [1u16, 0xb0a1] {
        let mut fault = native.clone();
        let GradSlot::Defined(original) = &native[1] else {
            unreachable!()
        };
        let mut bytes = original.bytes().to_vec();
        bytes[12..14].copy_from_slice(&first_word.to_le_bytes());
        fault[1] = GradSlot::Defined(EncodedTensor::new(vec![65], bytes));
        assert_eq!(
            super::gradients(&case, &scenario, (&actual, &fault)).0,
            CheckStatus::Fail
        );
    }

    assert!(!super::is_divergence("rms_norm", &scenario, 1));
    assert!(!super::is_divergence("layer_norm", &scenario, 0));
}

#[test]
fn conflict_scope_binds_fixture_attributes_seed_contract_scenario_and_order() {
    let scenario = scenarios("layer_norm", true)
        .into_iter()
        .find(|scenario| scenario.name == "half_bf16_large_constant")
        .unwrap();
    let case = case(&scenario, 0);
    assert!(super::covers(&case, &scenario));

    let mut faults = vec![case.clone(); 6];
    faults[0].fixture = scenarios("layer_norm", false).remove(0).fixture;
    faults[1].attributes[0] ^= 1;
    faults[2].seed.as_mut().unwrap()[0] += 1.0;
    faults[3].contract = crate::OperationContract::new("layer_norm", "wrong");
    faults[4].scenario = "unrelated".into();
    faults[5].derivative_order = 1;

    for fault in faults {
        assert!(!super::covers(&fault, &scenario));
        assert_eq!(
            super::forward(
                &fault,
                &scenario,
                (
                    std::slice::from_ref(&scenario.output),
                    std::slice::from_ref(&scenario.output)
                )
            )
            .status(),
            CheckStatus::Fail
        );
    }

    let mut fault = scenario;
    fault.seed[0] += 1.0;
    assert!(!super::is_divergence("layer_norm", &fault, 0));
}

#[test]
fn native_multiple_axis_parameter_conflict_keeps_whole_thread_forms() {
    let scenario = scenarios("layer_norm", false)
        .into_iter()
        .find(|scenario| scenario.name == "half_f16_multiple_axes")
        .unwrap();
    let case = case(&scenario, 1);
    assert!(super::covers(&case, &scenario));
    let actual: Vec<_> = scenario
        .gradients
        .iter()
        .cloned()
        .map(GradSlot::Defined)
        .collect();
    let mut native = actual.clone();

    for form in [
        [0x3c64u16, 0xb945, 0x2caf, 0x3307, 0x3707, 0xbc64],
        [0x3c64, 0xb944, 0x2cae, 0x3306, 0x3708, 0xbc64],
        [0x3c64, 0xb944, 0x2cae, 0x3306, 0x3704, 0xbc64],
    ] {
        native[1] = GradSlot::Defined(EncodedTensor::new(
            vec![2, 3],
            form.into_iter().flat_map(u16::to_le_bytes).collect(),
        ));
        assert_eq!(
            super::gradients(&case, &scenario, (&actual, &native)).0,
            CheckStatus::Pass
        );
    }

    let mut bytes = scenario.gradients[1].bytes().to_vec();
    bytes[2..4].copy_from_slice(&0xb945u16.to_le_bytes());
    native[1] = GradSlot::Defined(EncodedTensor::new(vec![2, 3], bytes));
    assert_eq!(
        super::gradients(&case, &scenario, (&actual, &native)).0,
        CheckStatus::Fail
    );

    let mut fault = case;
    fault.attributes[0] = 1;
    assert!(!super::covers(&fault, &scenario));
}

#[test]
fn native_subnormal_parameter_conflict_keeps_exact_forms_and_every_slot_gate() {
    let scenario = scenarios("layer_norm", true)
        .into_iter()
        .find(|scenario| scenario.name == "half_bf16_subnormal")
        .unwrap();
    let case = case(&scenario, 1);
    assert!(super::covers(&case, &scenario));
    let actual: Vec<_> = scenario
        .gradients
        .iter()
        .cloned()
        .map(GradSlot::Defined)
        .collect();
    let mut native = actual.clone();

    for last in [0x816du16, 0x816e] {
        let words = [0x016d, 0x011e, 0x819e, 0, 0x018a, 0x811e, last];
        let bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
        native[1] = GradSlot::Defined(EncodedTensor::new(vec![7], bytes.clone()));
        assert_eq!(
            super::gradients(&case, &scenario, (&actual, &native)).0,
            CheckStatus::Pass
        );
        for index in 0..7 {
            let mut fault = native.clone();
            let mut changed = bytes.clone();
            changed[index * 2] ^= 2;
            fault[1] = GradSlot::Defined(EncodedTensor::new(vec![7], changed));
            assert_eq!(
                super::gradients(&case, &scenario, (&actual, &fault)).0,
                CheckStatus::Fail
            );
        }
    }

    for slot in 0..3 {
        let mut fault = actual.clone();
        let mut bytes = scenario.gradients[slot].bytes().to_vec();
        bytes[..2].copy_from_slice(&encode(100.0, true).to_le_bytes());
        fault[slot] = GradSlot::Defined(EncodedTensor::new(
            scenario.gradients[slot].shape().to_vec(),
            bytes,
        ));
        assert_eq!(
            super::gradients(&case, &scenario, (&fault, &native)).0,
            CheckStatus::Fail
        );
    }

    let mut fault = case;
    fault.seed.as_mut().unwrap()[0] += 1.0;
    assert!(!super::covers(&fault, &scenario));
    assert!(!super::is_divergence("rms_norm", &scenario, 1));
    assert!(!super::is_divergence("layer_norm", &scenario, 0));
}
