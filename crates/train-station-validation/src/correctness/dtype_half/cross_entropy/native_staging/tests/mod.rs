use super::{covers, expected, forward, is_divergence, vjp};
use crate::correctness::dtype_half::cross_entropy::scenarios;
use crate::correctness::{CheckStatus, ComparisonOutcome};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn only_exact_f16_spatial_rows_use_the_native_model_and_faults_still_fail() {
    let mut covered = Vec::new();
    for brain in [false, true] {
        for mut scenario in scenarios(brain) {
            if !is_divergence("cross_entropy", &scenario, 1) {
                continue;
            }

            covered.push(scenario.name.clone());
            let case = crate::correctness::dtype_half::cases("cross_entropy")
                .unwrap()
                .into_iter()
                .find(|case| case.scenario == scenario.name && case.derivative_order == 1)
                .unwrap();
            assert!(covers(&case, &scenario));

            let mut forced = case.clone();
            forced.force_path = Some(("cross_entropy_cpu_scalar".into(), "1.0.0".into()));
            assert!(covers(&forced, &scenario));
            forced.force_path.as_mut().unwrap().1 = "9.0.0".into();
            assert!(!covers(&forced, &scenario));

            let mut unrelated = case.clone();
            unrelated.path = "unrelated".into();
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.force_path = Some(("unrelated".into(), "1.0.0".into()));
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.scenario.push_str("_unrelated");
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.contract = crate::OperationContract::new("abs", "1.0.0");
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.attributes[0] = 1;
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.seed.as_mut().unwrap()[0] = 1.0;
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case.clone();
            unrelated.fixture = crate::Fixture::new(Vec::new(), Vec::new());
            assert!(!covers(&unrelated, &scenario));

            let mut unrelated = case;
            unrelated.derivative_order = 2;
            assert!(!covers(&unrelated, &scenario));

            let native_output = expected(&scenario).0;
            let actual_output = std::slice::from_ref(&scenario.output);
            assert_eq!(
                forward(
                    &scenario,
                    (actual_output, std::slice::from_ref(&native_output))
                )
                .status(),
                CheckStatus::Pass
            );

            for slot in 0..native_output.bytes().len() / 2 {
                let mut bytes = native_output.bytes().to_vec();
                bytes[2 * slot + 1] ^= 0x40;
                let fault = EncodedTensor::new(native_output.shape().to_vec(), bytes);
                assert_eq!(
                    forward(&scenario, (actual_output, &[fault])).status(),
                    CheckStatus::Fail
                );
            }

            let target = expected(&scenario).1;
            let candidate = [
                GradSlot::Defined(scenario.gradients[0].clone()),
                GradSlot::Unused,
            ];
            let native = [GradSlot::Defined(target.clone()), GradSlot::Unused];
            let score: ComparisonOutcome = vjp(&scenario, (&candidate, &native));
            assert_eq!(score.status(), CheckStatus::Pass);

            for slot in 0..target.bytes().len() / 2 {
                let mut bytes = target.bytes().to_vec();
                bytes[2 * slot + 1] ^= 0x40;
                let fault = [
                    GradSlot::Defined(EncodedTensor::new(target.shape().to_vec(), bytes)),
                    GradSlot::Unused,
                ];
                assert_eq!(
                    vjp(&scenario, (&candidate, &fault)).status(),
                    CheckStatus::Fail
                );
            }

            scenario.seed[0] = 1.0;
            assert!(!is_divergence("cross_entropy", &scenario, 1));
        }
    }
    assert_eq!(covered, ["half_f16_spatial"]);
}
