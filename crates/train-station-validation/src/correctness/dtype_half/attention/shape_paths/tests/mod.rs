use super::{FAMILY, boundary, covers, fixtures, forward, is_divergence, whole};
use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckKind, CheckStatus, ObligationKind, ReferenceNote, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};

const NAMES: [&str; 6] = [
    "half_f16_blhe_transposed",
    "half_f16_gqa_blhe_transposed",
    "half_bf16_blhe_transposed",
    "half_bf16_gqa_blhe_transposed",
    "half_bf16_gqa_rank_five",
    "half_bf16_gqa_heap_rank",
];

fn scenario(name: &str) -> Scenario {
    super::super::scenarios(name.starts_with("half_bf16"))
        .into_iter()
        .find(|scenario| scenario.name == name)
        .unwrap()
}

fn prototype(scenario: &Scenario, order: u32) -> SeedCase {
    dtype_half::cases(FAMILY)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == scenario.name && case.derivative_order == order)
        .unwrap()
}

fn encoded(shape: &[usize], words: &[u16]) -> EncodedTensor {
    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    )
}

fn gradients(scenario: &Scenario, native: bool) -> Vec<GradSlot> {
    let boundary = boundary(&scenario.name).unwrap();
    let words = if native {
        boundary.forms.native_gradients
    } else {
        boundary.forms.gradients
    };
    scenario
        .fixture
        .bases()
        .iter()
        .zip(words)
        .map(|(base, words)| GradSlot::Defined(encoded(base.shape(), words)))
        .collect()
}

#[test]
fn exactly_ten_shape_obligations_retain_independent_and_invariance_checks() {
    let mut selected = 0;
    for brain in [false, true] {
        for scenario in super::super::scenarios(brain) {
            for order in [0, 1] {
                if is_divergence(FAMILY, &scenario, order) {
                    assert!(NAMES.contains(&scenario.name.as_str()));
                    let case = prototype(&scenario, order);
                    assert!(covers(&case, &scenario));
                    let row = dtype_half::ledger(FAMILY, &scenario, order);
                    assert_eq!(row.kind(), ObligationKind::WorkspaceDivergence);
                    assert_eq!(row.reference(), ReferenceNote::NormalizedOracle);
                    assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
                    assert!(case.checks.contains(&if order == 0 {
                        CheckKind::AccuracyOracle
                    } else {
                        CheckKind::GradientOracle
                    }));
                    selected += 1;
                }
            }
        }
    }

    assert_eq!(selected, 10);

    for case in crate::correctness::seed_cases_for(FAMILY, true).unwrap() {
        if case.gap || !NAMES.contains(&case.scenario.as_str()) {
            continue;
        }
        let scenario = scenario(&case.scenario);
        assert_eq!(
            covers(&case, &scenario),
            is_divergence(FAMILY, &scenario, case.derivative_order)
        );
    }
}

#[test]
fn frozen_inputs_attributes_seeds_and_complete_case_identity_bound_the_disposition() {
    for name in NAMES {
        let original = scenario(name);
        let original_case = prototype(&original, 0);
        assert!(covers(&original_case, &original));

        let faults: &[fn(&mut SeedCase)] = &[
            |case| case.family = "matmul".into(),
            |case| case.scenario.push_str("_other"),
            |case| case.case_id.push_str("_other"),
            |case| case.path.push_str("_other"),
            |case| case.obligation_ids[0].push_str("_other"),
            |case| case.obligation_ids.clear(),
            |case| {
                case.checks
                    .retain(|check| *check != CheckKind::CanonicalInvariance)
            },
            |case| {
                case.checks
                    .retain(|check| *check != CheckKind::AccuracyOracle)
            },
            |case| case.contract = case.contract.reference("other"),
            |case| case.contract = case.contract.shape_grammar("other"),
            |case| case.contract = case.contract.dtypes(&["bf16"]),
            |case| case.attributes[0] ^= 4,
            |case| case.seed.as_mut().unwrap()[0] = -0.0,
            |case| case.seed = None,
            |case| case.seed_wide = Some(vec![0.0; 32]),
            |case| case.expected_error = true,
            |case| case.expected_error_kind = Some(train_station::ErrorKind::Shape),
            |case| case.gap = true,
            |case| case.equivalence = "direct",
            |case| case.derivative_order = 2,
            |case| case.force_path = Some(("softmax_cpu_scalar".into(), "1.0.0".into())),
            |case| case.force_path = Some(("attention_softmax_cpu_scalar".into(), "other".into())),
            |case| case.fixture = case.fixture.clone().with_generation_seed(Some(1)),
        ];

        for fault in faults {
            let mut changed = original_case.clone();
            fault(&mut changed);
            assert!(!covers(&changed, &original), "{name}");
        }

        for fault in 0..6 {
            let mut changed = scenario(name);
            match fault {
                0 => changed.brain = !changed.brain,
                1 => changed.attributes[0] ^= 4,
                2 => changed.seed[0] = 0.0,
                3 => changed.fixture = changed.fixture.with_generation_seed(Some(1)),
                4 => changed.output = EncodedTensor::new(vec![32], changed.output.bytes().to_vec()),
                _ => {
                    let mut bases = changed.fixture.bases().to_vec();
                    let base = &bases[0];
                    let mut bytes = base.bytes().to_vec();
                    bytes[0] ^= 1;
                    bases[0] = crate::StorageBase::typed(
                        base.id(),
                        base.dtype(),
                        (base.shape().to_vec(), bytes),
                    );
                    changed.fixture =
                        crate::Fixture::new(bases, changed.fixture.tensors().to_vec());
                }
            }
            assert!(!is_divergence(FAMILY, &changed, 0), "{name} fault {fault}");
        }
    }
}

#[test]
fn whole_forms_reject_a_fault_in_every_word_and_every_requested_slot() {
    for name in NAMES {
        let scenario = scenario(name);
        let boundary = boundary(name).unwrap();
        let case = prototype(&scenario, 0);
        let shape = fixtures::output_shape(&boundary);
        let actual = encoded(&shape, boundary.forms.output);
        let native = encoded(&shape, boundary.forms.native_output);

        assert_eq!(
            forward(
                &case,
                &scenario,
                std::slice::from_ref(&actual),
                std::slice::from_ref(&native),
            )
            .status(),
            CheckStatus::Pass
        );

        for expected in [boundary.forms.output, boundary.forms.native_output] {
            for index in 0..expected.len() {
                let mut changed = expected.to_vec();
                changed[index] ^= 1;
                assert!(!whole(&encoded(&shape, &changed), &shape, expected));
            }
        }

        let mut changed = native.bytes().to_vec();
        changed[0] ^= 1;
        let wrong = EncodedTensor::new(native.shape().to_vec(), changed);
        assert_eq!(
            forward(&case, &scenario, &[actual], &[wrong]).status(),
            CheckStatus::Fail
        );

        if !boundary.vjp {
            continue;
        }

        let case = prototype(&scenario, 1);
        let actual = gradients(&scenario, false);
        let native = gradients(&scenario, true);

        assert_eq!(
            super::gradients(&case, &scenario, &actual, &native).status(),
            CheckStatus::Pass
        );

        for forms in [boundary.forms.gradients, boundary.forms.native_gradients] {
            for (base, words) in scenario.fixture.bases().iter().zip(forms) {
                for index in 0..words.len() {
                    let mut changed = words.to_vec();
                    changed[index] ^= 1;
                    assert!(!whole(
                        &encoded(base.shape(), &changed),
                        base.shape(),
                        words
                    ));
                }
            }
        }

        for slot in 0..3 {
            let mut changed = native.clone();
            changed[slot] = GradSlot::Unused;
            assert_eq!(
                super::gradients(&case, &scenario, &actual, &changed).status(),
                CheckStatus::Fail
            );
        }

        assert_eq!(
            super::gradients(&case, &scenario, &actual[..2], &native).status(),
            CheckStatus::Fail
        );
    }
}
