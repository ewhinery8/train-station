use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckStatus, ObligationKind, seed_cases_for};
use crate::worker::{EncodedTensor, GradSlot};

use super::{covers, frozen_fixture, gradients, is_divergence, vjp};

fn scenario(brain: bool) -> Scenario {
    dtype_half::scenarios("matmul")
        .into_iter()
        .find(|row| row.brain == brain && row.name.ends_with("shape_matrix_vector"))
        .unwrap()
}

#[test]
fn half_vector_zero_relation_is_bound_to_exact_cells_and_rejects_faults() {
    for brain in [false, true] {
        let scenario = scenario(brain);
        let case = dtype_half::cases("matmul")
            .unwrap()
            .into_iter()
            .find(|row| row.scenario == scenario.name && row.derivative_order == 1)
            .unwrap();

        let candidate = gradients(brain, false);
        let native = gradients(brain, true);

        assert!(covers(&case, &scenario));
        assert_eq!(
            vjp(&case, &scenario, (&candidate, &native)).status(),
            CheckStatus::Pass
        );
        assert_eq!(
            vjp(&case, &scenario, (&candidate, &candidate)).status(),
            CheckStatus::Fail
        );
        assert_eq!(
            vjp(&case, &scenario, (&native, &native)).status(),
            CheckStatus::Fail
        );

        for slot in 0..2 {
            let mut wrong = native.clone();
            let GradSlot::Defined(tensor) = &wrong[slot] else {
                unreachable!()
            };
            let mut bytes = tensor.bytes().to_vec();
            bytes[0] ^= 1;
            wrong[slot] = GradSlot::Defined(EncodedTensor::new(tensor.shape().to_vec(), bytes));
            assert_eq!(
                vjp(&case, &scenario, (&candidate, &wrong)).status(),
                CheckStatus::Fail
            );
            wrong[slot] = GradSlot::Unused;
            assert_eq!(
                vjp(&case, &scenario, (&candidate, &wrong)).status(),
                CheckStatus::Fail
            );
        }

        let mut wrong = case.clone();
        wrong.seed.as_mut().unwrap()[0] = 0.75;
        assert!(!covers(&wrong, &scenario));
        wrong = case.clone();
        wrong.attributes.push(0);
        assert!(!covers(&wrong, &scenario));
        wrong = case.clone();
        wrong.contract = crate::OperationContract::new("matmul", "changed");
        assert!(!covers(&wrong, &scenario));
        wrong = case.clone();
        wrong.fixture = frozen_fixture(!brain);
        assert!(!covers(&wrong, &scenario));

        let mut bases = scenario.fixture.bases().to_vec();
        let base = &bases[0];
        let mut bytes = base.bytes().to_vec();
        bytes[0] ^= 1;
        bases[0] =
            crate::StorageBase::typed(base.id(), base.dtype(), (base.shape().to_vec(), bytes));
        wrong = case.clone();
        wrong.fixture = crate::Fixture::new(bases, scenario.fixture.tensors().to_vec());
        assert!(!covers(&wrong, &scenario));
        wrong = case.clone();
        wrong.force_path = Some(("unobserved_typed_path".into(), "1.0.0".into()));
        assert!(!covers(&wrong, &scenario));
        wrong = case.clone();
        wrong.derivative_order = 0;
        assert!(!covers(&wrong, &scenario));

        let mut altered = dtype_half::scenarios("matmul")
            .into_iter()
            .find(|row| row.brain == brain && row.name.ends_with("shape_matrix_vector"))
            .unwrap();
        altered.seed[0] = 0.75;
        assert!(!is_divergence("matmul", &altered, 1));
        assert!(!is_divergence("matmul", &scenario, 0));

        let rows = dtype_half::ledger_rows();
        let matched: Vec<_> = rows
            .iter()
            .filter(|row| {
                row.family() == "matmul"
                    && row.scenario() == scenario.name
                    && row.kind() == ObligationKind::WorkspaceDivergence
            })
            .collect();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].derivative_order(), 1);
    }
}

#[test]
fn registered_half_vector_force_copies_keep_exact_version_and_name_binding() {
    let cases = seed_cases_for("matmul", true).unwrap();
    for brain in [false, true] {
        let scenario = scenario(brain);
        let expected_paths = crate::correctness::training_paths::paths(
            "matmul",
            &scenario.fixture,
            &scenario.attributes,
        )
        .unwrap()
        .into_iter()
        .filter(|path| crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref()))
        .count();

        let forced: Vec<_> = cases
            .iter()
            .filter(|case| {
                case.scenario == scenario.name
                    && case.derivative_order == 1
                    && case.force_path.is_some()
                    && !case.gap
            })
            .collect();

        assert!(!forced.is_empty());
        assert_eq!(forced.len(), expected_paths);

        for case in forced {
            let (name, version) = case.force_path.as_ref().unwrap();
            assert!(matches!(
                name.as_str(),
                "matmul_cpu_scalar" | "matmul_cpu_sse" | "matmul_cpu_avx2" | "matmul_cpu_avx512"
            ));
            assert_eq!(version, "1.0.0");
            assert!(covers(case, &scenario), "{}", case.case_id);
            assert_eq!(
                vjp(
                    case,
                    &scenario,
                    (&gradients(brain, false), &gradients(brain, true))
                )
                .status(),
                CheckStatus::Pass
            );
            for wrong_name in ["matmul_f64_cpu", "matmul_cpu_unregistered"] {
                let mut wrong = case.clone();
                wrong.force_path.as_mut().unwrap().0 = wrong_name.into();
                assert!(!covers(&wrong, &scenario));
            }
        }
    }
}
