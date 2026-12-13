//! Pinned generic prod/mean recipes, independent expectations and nonuniform complex seeds.

use super::super::{
    CheckStatus, EncodedTensor, GradSlot, dtype_complex, gradients, judge, split_outcome,
};
use crate::worker::{CaseRequest, ProtocolLimits, RunKind, probe_native_case};

#[test]
fn complex_reductions_native_forward_and_seeded_vjp_match_independent_expectations() {
    let mut observations = 0;
    for family in ["product", "mean"] {
        for scenario in dtype_complex::scenarios(family) {
            let request = CaseRequest::new(
                &scenario.name,
                (family, "1.0.0"),
                (
                    scenario.attributes.clone(),
                    scenario.fixture.encode().unwrap(),
                ),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed.clone());

            let actual =
                split_outcome(probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap())
                    .unwrap();

            assert_eq!(
                native_forward(family, &actual.outputs, &scenario),
                (CheckStatus::Pass, None),
                "{family}/{} forward observed={:?} expected={:?}",
                scenario.name,
                actual
                    .outputs
                    .iter()
                    .map(|tensor| (
                        tensor.shape(),
                        &tensor.bytes()[..tensor.bytes().len().min(64)]
                    ))
                    .collect::<Vec<_>>(),
                (
                    scenario.output.shape(),
                    &scenario.output.bytes()[..scenario.output.bytes().len().min(64)]
                )
            );

            let expected: Vec<_> = scenario
                .gradients
                .into_iter()
                .map(GradSlot::Defined)
                .collect();
            assert_eq!(
                gradients(&actual.grads, &expected, scenario.narrow),
                (CheckStatus::Pass, None),
                "{family}/{} VJP",
                scenario.name
            );

            observations += 1;
        }
    }

    assert_eq!(observations, 132);
}

fn native_forward(
    family: &str,
    actual: &[EncodedTensor],
    scenario: &dtype_complex::Scenario,
) -> (CheckStatus, Option<String>) {
    let canonical = judge(
        actual,
        std::slice::from_ref(&scenario.output),
        scenario.narrow,
    );

    if canonical.0 != CheckStatus::Pass
        && dtype_complex::has_product_overflow_reference_conflict(family, &scenario.name)
    {
        // DEFAULT gives (NaN,+Inf) and AVX2 contracts the real component to (-Inf).
        let avx2 = scalar([f64::NEG_INFINITY, f64::INFINITY], scenario.narrow);
        let native = judge(actual, &[avx2], scenario.narrow);

        if native.0 == CheckStatus::Pass {
            return native;
        }
    }

    canonical
}

fn scalar(components: [f64; 2], narrow: bool) -> EncodedTensor {
    let bytes = if narrow {
        components
            .into_iter()
            .flat_map(|component| (component as f32).to_le_bytes())
            .collect()
    } else {
        components.into_iter().flat_map(f64::to_le_bytes).collect()
    };

    EncodedTensor::new(vec![], bytes)
}

#[test]
fn product_native_overflow_gate_accepts_only_the_two_observed_cpu_results() {
    let scenarios = dtype_complex::scenarios("product");
    for narrow in [true, false] {
        let find = |suffix| {
            scenarios
                .iter()
                .find(|scenario| scenario.narrow == narrow && scenario.name.ends_with(suffix))
                .unwrap()
        };

        let overflow = find("_reduce_overflow");
        let finite = find("_reduce_tail_1");

        for observed in [
            [f64::NAN, f64::INFINITY],
            [f64::NEG_INFINITY, f64::INFINITY],
        ] {
            let actual = [scalar(observed, narrow)];

            assert_eq!(
                native_forward("product", &actual, overflow).0,
                CheckStatus::Pass
            );
            assert_eq!(
                native_forward("product", &actual, finite).0,
                CheckStatus::Fail
            );
        }

        for fault in [
            [f64::INFINITY, f64::INFINITY],
            [f64::NAN, f64::NEG_INFINITY],
            [f64::NEG_INFINITY, f64::NAN],
        ] {
            let actual = [scalar(fault, narrow)];

            assert_eq!(
                native_forward("product", &actual, overflow).0,
                CheckStatus::Fail
            );
        }
    }
}
