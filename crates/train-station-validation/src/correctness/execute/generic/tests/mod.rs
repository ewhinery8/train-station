//! Exact native and independent sign gates for the frozen F32 lane-reduction divergence.

use super::forward_rows;
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::oracle::extrema::native_lane_outputs;
use crate::correctness::{CheckKind, CheckStatus, SeedCase, seed_cases_for};
use crate::worker::{EncodedTensor, PathId};

fn frozen_cases() -> Vec<SeedCase> {
    ["min", "max"]
        .into_iter()
        .flat_map(|family| seed_cases_for(family, true).unwrap())
        .filter(|case| {
            case.scenario == "lane_signed_zero" && case.derivative_order == 0 && !case.gap
        })
        .collect()
}

fn outputs(case: &SeedCase, value: f32) -> SplitOutcome {
    let (path, version) = case
        .force_path
        .as_ref()
        .map_or((case.path.as_str(), "1.0.0"), |(path, version)| {
            (path.as_str(), version.as_str())
        });
    SplitOutcome {
        outputs: vec![EncodedTensor::new(Vec::new(), value.to_le_bytes().to_vec())],
        grads: Vec::new(),
        paths: vec![PathId::new(path, version)],
    }
}

#[test]
fn frozen_lane_zero_gate_checks_each_sign_and_rejects_scope_changes() {
    use crate::correctness::oracle::{OracleStatus, score_forward};
    use crate::correctness::{EquivalenceKind, ObligationKind};

    let cases = frozen_cases();
    assert_eq!(cases.len(), 8);

    for case in cases {
        assert_eq!(
            case.equivalence,
            EquivalenceKind::WorkspaceDivergence.as_str()
        );
        assert_eq!(
            native_lane_outputs(&case).unwrap()[0].bytes(),
            0.0f32.to_le_bytes()
        );
        for (native, expected) in [
            (0.0f32, CheckStatus::Pass),
            (-0.0, CheckStatus::Fail),
            (f32::from_bits(1), CheckStatus::Fail),
            (1.0, CheckStatus::Fail),
            (f32::INFINITY, CheckStatus::Fail),
            (f32::NAN, CheckStatus::Fail),
        ] {
            let rows = forward_rows(&case, &outputs(&case, -0.0), Some(&outputs(&case, native)));
            assert_eq!(
                rows.iter()
                    .find(|row| row.kind == CheckKind::ForwardValues)
                    .unwrap()
                    .status,
                expected
            );
        }

        let mut input = vec![0.0f32; 33];
        input[0] = -0.0;
        for (candidate, expected) in [(-0.0, OracleStatus::Pass), (0.0, OracleStatus::Fail)] {
            assert_eq!(
                score_forward(
                    &case.family,
                    std::slice::from_ref(&input),
                    &[vec![33]],
                    &case.attributes,
                    &[candidate],
                    None
                )
                .status(),
                expected
            );
        }

        let mut altered = case.clone();
        altered.attributes.push(255);
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.fixture = seed_cases_for(&case.family, false)
            .unwrap()
            .into_iter()
            .find(|source| source.scenario == "lane_width_33")
            .unwrap()
            .fixture;
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.seed = Some(vec![1.0]);
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        altered.checks.pop();
        assert!(native_lane_outputs(&altered).is_none());

        let mut altered = case.clone();
        if let Some((_, version)) = &mut altered.force_path {
            *version = "2.0.0".to_string();
            assert!(native_lane_outputs(&altered).is_none());
        }
    }

    let mut rows = Vec::new();
    crate::correctness::shipping_reduce::push_reductions(&mut rows);
    for row in rows
        .iter()
        .filter(|row| row.scenario() == "lane_signed_zero")
    {
        let expected = if matches!(row.family(), "min" | "max") {
            ObligationKind::WorkspaceDivergence
        } else {
            ObligationKind::SupportedDomain
        };
        assert_eq!(row.kind(), expected);
        assert!(row.kind().is_required());
    }
}
