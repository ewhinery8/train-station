use crate::correctness::dtype_half::{Scenario, encode, normalization::scenarios};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn selected() -> Vec<Scenario> {
    [false, true]
        .into_iter()
        .flat_map(|brain| scenarios("layer_norm", brain))
        .filter(|scenario| super::shape_class(scenario).is_some())
        .collect()
}

fn native(scenario: &Scenario) -> Vec<GradSlot> {
    let mut slots: Vec<_> = scenario
        .gradients
        .iter()
        .cloned()
        .map(GradSlot::Defined)
        .collect();
    slots[1] = GradSlot::Defined(EncodedTensor::new(
        vec![4],
        super::forms(scenario)
            .1
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
    ));

    slots
}

fn check(
    case: &SeedCase,
    scenario: &Scenario,
    actual: &[GradSlot],
    native: &[GradSlot],
) -> CheckStatus {
    super::super::gradients(case, scenario, (actual, native)).0
}

#[test]
fn n10_affine_position_conflicts_keep_every_slot_and_complete_native_word_gates() {
    let cases = crate::correctness::dtype_half::cases("layer_norm").unwrap();
    let scenarios = selected();
    assert_eq!(scenarios.len(), 8);

    for scenario in scenarios {
        let case = cases
            .iter()
            .find(|case| case.scenario == scenario.name && case.derivative_order == 1)
            .unwrap();
        assert!(super::super::covers(case, &scenario));

        for kind in [
            CheckKind::Vjp,
            CheckKind::GradientState,
            CheckKind::GradientOracle,
            CheckKind::CanonicalInvariance,
        ] {
            assert!(case.checks.contains(&kind));
        }

        let actual: Vec<_> = scenario
            .gradients
            .iter()
            .cloned()
            .map(GradSlot::Defined)
            .collect();
        let observed = native(&scenario);

        assert_eq!(
            check(case, &scenario, &actual, &observed),
            CheckStatus::Pass,
            "{}",
            scenario.name
        );

        for slot in 0..3 {
            for candidate_fault in [false, true] {
                let mut fault = if candidate_fault {
                    actual.clone()
                } else {
                    observed.clone()
                };
                let GradSlot::Defined(tensor) = &fault[slot] else {
                    unreachable!()
                };
                let mut bytes = tensor.bytes().to_vec();
                bytes[..2].copy_from_slice(&encode(100.0, scenario.brain).to_le_bytes());
                fault[slot] = GradSlot::Defined(EncodedTensor::new(tensor.shape().to_vec(), bytes));

                let status = if candidate_fault {
                    check(case, &scenario, &fault, &observed)
                } else {
                    check(case, &scenario, &actual, &fault)
                };
                assert_eq!(status, CheckStatus::Fail, "{} slot{slot}", scenario.name);
            }
        }

        for slot in 0..3 {
            for word in 0..scenario.gradients[slot].bytes().len() / 2 {
                for candidate_fault in [false, true] {
                    let mut fault = if candidate_fault {
                        actual.clone()
                    } else {
                        observed.clone()
                    };
                    let GradSlot::Defined(tensor) = &fault[slot] else {
                        unreachable!()
                    };
                    let mut bytes = tensor.bytes().to_vec();
                    bytes[word * 2] ^= 1;
                    fault[slot] =
                        GradSlot::Defined(EncodedTensor::new(tensor.shape().to_vec(), bytes));

                    let status = if candidate_fault {
                        check(case, &scenario, &fault, &observed)
                    } else {
                        check(case, &scenario, &actual, &fault)
                    };
                    assert_eq!(
                        status,
                        CheckStatus::Fail,
                        "{} slot{slot} word{word}",
                        scenario.name
                    );
                }
            }
        }

        let mut permuted_native = observed.clone();
        let mut bytes: Vec<_> = super::forms(&scenario)
            .1
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        bytes[0] ^= 2;
        permuted_native[1] = GradSlot::Defined(EncodedTensor::new(vec![4], bytes));

        assert_eq!(
            check(case, &scenario, &actual, &permuted_native),
            CheckStatus::Fail
        );

        for fault in [vec![], vec![GradSlot::Unused; 3]] {
            assert_eq!(check(case, &scenario, &fault, &observed), CheckStatus::Fail);
            assert_eq!(check(case, &scenario, &actual, &fault), CheckStatus::Fail);
        }
    }
}

fn changed_storage(fixture: &Fixture) -> Fixture {
    let mut bases = fixture.bases().to_vec();
    let source = &bases[0];
    let mut bytes = source.bytes().to_vec();
    bytes[0] ^= 1;
    bases[0] = StorageBase::typed(
        source.id(),
        source.dtype(),
        (source.shape().to_vec(), bytes),
    );
    Fixture::new(bases, fixture.tensors().to_vec())
}

fn changed_recipe(fixture: &Fixture) -> Fixture {
    let mut tensors = fixture.tensors().to_vec();
    let source = &tensors[0];
    tensors[0] = FixtureTensor::new(
        source.name(),
        TensorLayout {
            shape: source.shape().to_vec(),
            byte_strides: source.byte_strides().to_vec(),
            byte_offset: source.byte_offset(),
        },
        TensorIdentity {
            base_id: source.base_id().into(),
            leaf_id: source.leaf_id().map(str::to_string),
            view_recipe: ViewRecipe::DetachAlias,
        },
    );
    Fixture::new(fixture.bases().to_vec(), tensors)
}

#[test]
fn n10_affine_position_relation_binds_original_fixture_seed_attributes_and_typed_path() {
    let cases = crate::correctness::dtype_half::cases("layer_norm").unwrap();
    for mut scenario in selected() {
        let case = cases
            .iter()
            .find(|case| case.scenario == scenario.name && case.derivative_order == 1)
            .unwrap();

        for suffix in ["", "_sse", "_avx2", "_avx512"] {
            let mut path = case.clone();
            path.path = format!("layer_norm_cpu_typed{suffix}");
            path.force_path = Some((path.path.clone(), "1.0.0".into()));
            assert!(super::super::covers(&path, &scenario));
        }

        let mut faults = vec![case.clone(); 10];
        faults[0].fixture = changed_storage(&case.fixture);
        faults[1].fixture = changed_recipe(&case.fixture);
        faults[2].attributes[0] ^= 1;
        faults[3].seed.as_mut().unwrap()[0] += 0.25;
        faults[4].scenario.push_str("_permuted");
        faults[5].contract = crate::OperationContract::new("layer_norm", "wrong");
        faults[6].derivative_order = 0;
        faults[7].path.push_str("_unregistered");
        faults[8].gap = true;
        faults[9].expected_error = true;

        for fault in faults {
            assert!(!super::super::covers(&fault, &scenario));
        }

        assert!(!super::is_divergence("rms_norm", &scenario, 1));
        assert!(!super::is_divergence("layer_norm", &scenario, 0));

        let original = scenario.fixture.clone();
        scenario.fixture = changed_storage(&original);
        assert!(!super::is_divergence("layer_norm", &scenario, 1));
        scenario.fixture = changed_recipe(&original);
        assert!(!super::is_divergence("layer_norm", &scenario, 1));
        scenario.fixture = original;
        scenario.attributes[0] ^= 1;
        assert!(!super::is_divergence("layer_norm", &scenario, 1));
        scenario.attributes[0] ^= 1;
        scenario.seed.swap(0, 4);
        assert!(!super::is_divergence("layer_norm", &scenario, 1));
    }
}
