use super::{FAMILY, LOWER, SCENARIO, UPPER, compare, covers, is_divergence};
use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckKind, CheckStatus, ObligationKind, ReferenceNote, SeedCase};
use crate::worker::EncodedTensor;
use crate::{Fixture, StorageBase};

fn scenario() -> Scenario {
    dtype_half::attention::scenarios(true)
        .into_iter()
        .find(|scenario| scenario.name == SCENARIO)
        .unwrap()
}

fn case() -> SeedCase {
    dtype_half::cases(FAMILY)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == SCENARIO && case.derivative_order == 0)
        .unwrap()
}

fn encoded(words: [u16; 4]) -> EncodedTensor {
    EncodedTensor::new(
        vec![2, 2],
        words.into_iter().flat_map(u16::to_le_bytes).collect(),
    )
}

#[test]
fn only_the_frozen_bf16_forward_obligation_is_normalized() {
    let scenario = scenario();
    let case = case();
    assert!(covers(&case, &scenario));
    let mut divergences = Vec::new();
    for brain in [false, true] {
        for scenario in dtype_half::attention::scenarios(brain) {
            for order in [0, 1] {
                let row = dtype_half::ledger(FAMILY, &scenario, order);
                if is_divergence(FAMILY, &scenario, order) {
                    divergences.push((scenario.name.clone(), order));
                    assert_eq!(row.kind(), ObligationKind::WorkspaceDivergence);
                    assert_eq!(row.reference(), ReferenceNote::NormalizedOracle);
                } else if super::super::shape_paths::is_divergence(FAMILY, &scenario, order) {
                    assert_eq!(row.kind(), ObligationKind::WorkspaceDivergence);
                    assert_eq!(row.reference(), ReferenceNote::NormalizedOracle);
                } else {
                    assert_eq!(row.kind(), ObligationKind::SupportedDomain);
                    assert_eq!(row.reference(), ReferenceNote::Available);
                }
            }
        }
    }

    assert_eq!(divergences, [(SCENARIO.to_string(), 0)]);
    assert_eq!(case.equivalence, "workspace_divergence");
    assert!(case.checks.contains(&CheckKind::AccuracyOracle));
    assert!(case.checks.contains(&CheckKind::CanonicalInvariance));

    let public = crate::correctness::seed_cases_for(FAMILY, true).unwrap();
    let supported: Vec<_> = public
        .iter()
        .filter(|case| case.scenario == SCENARIO && case.derivative_order == 0 && !case.gap)
        .collect();
    assert!(supported.len() >= 2);
    for case in supported {
        assert!(covers(case, &scenario));
    }
}

#[test]
fn whole_output_forms_reject_zero_finite_nonfinite_shape_and_mixed_faults() {
    let lower = encoded(LOWER);
    let upper = encoded(UPPER);

    assert_eq!(
        dtype_half::attention::compare(&scenario(), std::slice::from_ref(&lower), None).status(),
        CheckStatus::Pass
    );

    for native in [&lower, &upper] {
        assert_eq!(
            compare(std::slice::from_ref(&lower), std::slice::from_ref(native)).status(),
            CheckStatus::Pass
        );
    }

    assert_eq!(
        compare(std::slice::from_ref(&upper), std::slice::from_ref(&upper)).status(),
        CheckStatus::Fail
    );

    for index in 0..4 {
        for word in [0x0000, 0x8000, 0x3f80, 0x7f80, 0xff80, 0x7fc0, 0xffc1] {
            let mut wrong = LOWER;
            wrong[index] = word;
            let wrong = encoded(wrong);
            assert_eq!(
                compare(std::slice::from_ref(&wrong), std::slice::from_ref(&upper)).status(),
                CheckStatus::Fail
            );
            assert_eq!(
                compare(std::slice::from_ref(&lower), std::slice::from_ref(&wrong)).status(),
                CheckStatus::Fail
            );
        }
    }

    let mut wrong = UPPER;
    wrong[0] ^= 1;
    assert_eq!(
        compare(std::slice::from_ref(&lower), &[encoded(wrong)]).status(),
        CheckStatus::Fail
    );

    for wrong in [
        EncodedTensor::new(vec![4], lower.bytes().to_vec()),
        EncodedTensor::new(vec![1, 2, 2], lower.bytes().to_vec()),
        EncodedTensor::new(vec![2, 2], lower.bytes()[..6].to_vec()),
        EncodedTensor::new(vec![2, 2], [lower.bytes(), &[0, 0]].concat()),
    ] {
        assert_eq!(
            compare(std::slice::from_ref(&wrong), std::slice::from_ref(&upper)).status(),
            CheckStatus::Fail
        );
        assert_eq!(
            compare(std::slice::from_ref(&lower), std::slice::from_ref(&wrong)).status(),
            CheckStatus::Fail
        );
    }

    assert_eq!(
        compare(&[], std::slice::from_ref(&upper)).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare(std::slice::from_ref(&lower), &[upper.clone(), upper]).status(),
        CheckStatus::Fail
    );
}

#[test]
fn full_case_guard_rejects_contract_seed_checks_ids_and_force_scope_faults() {
    let scenario = scenario();
    let original = case();

    let faults: &[fn(&mut SeedCase)] = &[
        |case| case.family = "matmul".into(),
        |case| case.scenario.push_str("_other"),
        |case| case.derivative_order = 1,
        |case| case.case_id.push_str("-other"),
        |case| case.path.push_str("_other"),
        |case| case.obligation_ids[0].push_str("/other"),
        |case| case.obligation_ids.clear(),
        |case| {
            case.checks
                .retain(|kind| *kind != CheckKind::AccuracyOracle)
        },
        |case| {
            case.checks
                .retain(|kind| *kind != CheckKind::CanonicalInvariance)
        },
        |case| case.checks.push(CheckKind::Vjp),
        |case| case.contract = case.contract.output_arity(2),
        |case| case.contract = case.contract.dtypes(&["bf16"]),
        |case| case.contract = case.contract.shape_grammar("other"),
        |case| case.contract = case.contract.reference("other"),
        |case| case.contract = case.contract.derivative_order(0),
        |case| {
            case.contract = case
                .contract
                .failure(train_station::operation::FailureBehavior::ContentFallible)
        },
        |case| case.seed.as_mut().unwrap()[0] = -0.0,
        |case| case.seed = None,
        |case| case.seed_wide = Some(vec![-1.0, 0.25, 0.5, -0.75]),
        |case| case.attributes[0] ^= 1,
        |case| case.attributes[16] ^= 1,
        |case| case.expected_error = true,
        |case| case.expected_error_kind = Some(train_station::ErrorKind::Shape),
        |case| case.gap = true,
        |case| case.equivalence = "direct",
        |case| case.force_path = Some(("attention_softmax_cpu_scalar".into(), "other".into())),
        |case| case.force_path = Some(("softmax_cpu_scalar".into(), "1.0.0".into())),
        |case| case.fixture = case.fixture.clone().with_generation_seed(Some(1)),
        |case| case.fixture = case.fixture.clone().with_output_ordinals(vec![1]),
        |case| case.fixture = case.fixture.clone().with_reversed_last_axis(0),
    ];

    for (index, fault) in faults.iter().enumerate() {
        let mut corrupted = original.clone();
        fault(&mut corrupted);
        assert!(!covers(&corrupted, &scenario), "fault {index}");
    }
}

#[test]
fn literal_fixture_and_scenario_guard_reject_storage_attributes_and_seed_faults() {
    for fault in 0..7 {
        let mut scenario = scenario();
        match fault {
            0 => scenario.brain = false,
            1 => scenario.name.push_str("_other"),
            2 => scenario.attributes[0] ^= 4,
            3 => scenario.seed[0] = 1.0,
            4 => scenario.output = EncodedTensor::new(vec![4], scenario.output.bytes().to_vec()),
            5 => scenario.fixture = scenario.fixture.with_generation_seed(Some(1)),
            _ => {
                let mut bases = scenario.fixture.bases().to_vec();
                let mut bytes = bases[0].bytes().to_vec();
                bytes[0] ^= 1;
                bases[0] = StorageBase::typed("query", "bf16", (vec![2, 2], bytes));
                scenario.fixture = Fixture::new(bases, scenario.fixture.tensors().to_vec());
            }
        }

        assert!(
            !is_divergence(FAMILY, &scenario, 0),
            "scenario fault {fault}"
        );
    }

    assert!(!is_divergence("matmul", &scenario(), 0));
    assert!(!is_divergence(FAMILY, &scenario(), 1));
}
