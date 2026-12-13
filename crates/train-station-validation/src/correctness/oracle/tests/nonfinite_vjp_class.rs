//! `add`, `sub`, `mul` and `div` gradient slots whose F64 VJP is NaN or infinite are scored as exact classes.

use super::super::score::score_vjp;
use super::super::types::OracleStatus;

const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

/// One scored pair: numerator or left, divisor or right, seed, and the two candidate gradients.
struct Pair<'a> {
    family: &'a str,
    left: f32,
    right: f32,
    seed: f32,
}

impl Pair<'_> {
    fn status(&self, left_gradient: f32, right_gradient: f32) -> OracleStatus {
        score_vjp(
            self.family,
            &[vec![self.left], vec![self.right]],
            &[vec![1], vec![1]],
            &[],
            &[self.seed],
            &[Some(vec![left_gradient]), Some(vec![right_gradient])],
            &[true, true],
        )
        .status()
    }

    fn assert_scored(&self, left_gradient: f32, right_gradient: f32) {
        assert_eq!(
            self.status(left_gradient, right_gradient),
            OracleStatus::Pass,
            "{} {} {} seed {}",
            self.family,
            self.left,
            self.right,
            self.seed
        );
    }

    fn assert_rejected(&self, left_gradient: f32, right_gradient: f32) {
        assert_eq!(
            self.status(left_gradient, right_gradient),
            OracleStatus::Fail,
            "{} {} {} seed {} plant ({left_gradient}, {right_gradient})",
            self.family,
            self.left,
            self.right,
            self.seed
        );
    }
}

#[test]
fn div_by_zero_scores_the_signed_infinity_and_nan_classes() {
    // seed / 0 = +Inf; -seed * 1 / 0 = -Inf.
    let positive = Pair {
        family: "div",
        left: 1.0,
        right: 0.0,
        seed: 1.0,
    };
    positive.assert_scored(INF, -INF);
    positive.assert_rejected(-INF, -INF);
    positive.assert_rejected(INF, INF);
    positive.assert_rejected(f32::MAX, -INF);
    positive.assert_rejected(NAN, -INF);
    positive.assert_rejected(INF, NAN);
    positive.assert_rejected(INF, 0.0);

    // A negative zero divisor flips both infinities.
    let negative_zero = Pair {
        family: "div",
        left: 1.0,
        right: -0.0,
        seed: 1.0,
    };
    negative_zero.assert_scored(-INF, -INF);
    negative_zero.assert_rejected(INF, -INF);

    // 0 / 0: the numerator gradient is an infinity and the divisor gradient is NaN.
    let both_zero = Pair {
        family: "div",
        left: 0.0,
        right: 0.0,
        seed: 1.0,
    };
    both_zero.assert_scored(INF, NAN);
    both_zero.assert_rejected(INF, 0.0);
    both_zero.assert_rejected(NAN, NAN);
}

#[test]
fn div_scores_nonfinite_seeds_and_values() {
    // An infinite seed over a finite divisor: seed / 2 = +Inf, -seed * 4 / 4 = -Inf.
    let seed = Pair {
        family: "div",
        left: 4.0,
        right: 2.0,
        seed: INF,
    };
    seed.assert_scored(INF, -INF);
    seed.assert_rejected(f32::MAX, -INF);
    seed.assert_rejected(-INF, -INF);

    // A NaN seed makes both gradients NaN.
    let nan_seed = Pair {
        family: "div",
        left: 4.0,
        right: 2.0,
        seed: NAN,
    };
    nan_seed.assert_scored(NAN, NAN);
    nan_seed.assert_rejected(0.0, NAN);

    // An infinite numerator leaves the numerator gradient finite and the divisor gradient -Inf.
    let infinite_left = Pair {
        family: "div",
        left: INF,
        right: 2.0,
        seed: 1.0,
    };
    infinite_left.assert_scored(0.5, -INF);
    infinite_left.assert_rejected(0.5, f32::MIN);
    infinite_left.assert_rejected(1.0, -INF);
}

#[test]
fn mul_scores_nonfinite_factors_and_seeds() {
    // Each gradient is the other factor times the seed.
    let infinite_factor = Pair {
        family: "mul",
        left: INF,
        right: 3.0,
        seed: 1.0,
    };
    infinite_factor.assert_scored(3.0, INF);
    infinite_factor.assert_rejected(3.0, f32::MAX);
    infinite_factor.assert_rejected(3.0, -INF);
    infinite_factor.assert_rejected(3.0, NAN);

    // Inf * 0 is NaN in both lanes' products.
    let infinite_seed = Pair {
        family: "mul",
        left: 2.0,
        right: 0.0,
        seed: INF,
    };
    infinite_seed.assert_scored(NAN, INF);
    infinite_seed.assert_rejected(0.0, INF);
    infinite_seed.assert_rejected(NAN, NAN);

    let nan_factor = Pair {
        family: "mul",
        left: NAN,
        right: 2.0,
        seed: 1.0,
    };
    nan_factor.assert_scored(2.0, NAN);
    nan_factor.assert_rejected(2.0, 0.0);
}

#[test]
fn add_and_sub_score_the_seed_class_in_each_slot() {
    // Add passes the seed to both slots; sub negates the right slot.
    let infinite = Pair {
        family: "add",
        left: 1.5,
        right: -2.0,
        seed: INF,
    };
    infinite.assert_scored(INF, INF);
    infinite.assert_rejected(f32::MAX, INF);
    infinite.assert_rejected(INF, -INF);
    infinite.assert_rejected(INF, NAN);

    let negative_infinite = Pair {
        family: "sub",
        left: 1.5,
        right: -2.0,
        seed: -INF,
    };
    negative_infinite.assert_scored(-INF, INF);
    negative_infinite.assert_rejected(-INF, -INF);
    negative_infinite.assert_rejected(INF, INF);
    negative_infinite.assert_rejected(-INF, f32::MAX);

    let nan = Pair {
        family: "sub",
        left: 1.5,
        right: -2.0,
        seed: NAN,
    };
    nan.assert_scored(NAN, NAN);
    nan.assert_rejected(0.0, NAN);
    nan.assert_rejected(NAN, INF);

    // A nonfinite operand leaves the gradient of add and sub finite: the finite score stays.
    let infinite_operand = Pair {
        family: "add",
        left: INF,
        right: NAN,
        seed: -0.5,
    };
    infinite_operand.assert_scored(-0.5, -0.5);
    infinite_operand.assert_rejected(0.5, -0.5);
}

#[test]
fn finite_lanes_beside_a_nonfinite_lane_keep_the_two_ulp_score() {
    let pair = Pair {
        family: "div",
        left: INF,
        right: 2.0,
        seed: 1.0,
    };
    pair.assert_rejected(0.5 + 0.5 * f32::EPSILON * 8.0, -INF);
}

#[test]
fn extrema_nan_selections_score_classes_and_preserve_finite_neighbors() {
    use crate::correctness::seed_cases_for;

    for family in ["min", "max"] {
        let cases = seed_cases_for(family, true).unwrap();
        let frozen: Vec<_> = cases
            .iter()
            .filter(|case| {
                case.scenario == "all_nan_seed"
                    && !case.gap
                    && case
                        .force_path
                        .as_ref()
                        .is_none_or(|(name, version)| name == &case.path && version == "1.0.0")
            })
            .collect();

        assert_eq!(frozen.len(), 2);
        for case in frozen {
            let input = case.fixture.import().unwrap()[0].to_vec::<f32>().unwrap();
            assert_eq!(input.len(), 51);
            assert!(input.iter().all(|value| value.is_nan()));
            assert_eq!(case.seed.as_deref(), Some([0.375, -0.75, 1.125].as_slice()));

            let score = |gradient: Vec<f32>| {
                score_vjp(
                    family,
                    std::slice::from_ref(&input),
                    &[vec![3, 17]],
                    &case.attributes,
                    case.seed.as_ref().unwrap(),
                    &[Some(gradient)],
                    &[true],
                )
                .status()
            };
            assert_eq!(score(vec![NAN; 51]), OracleStatus::Pass);

            for fault in [0.0, -0.0, INF, -INF, 1.0] {
                let mut gradient = vec![NAN; 51];
                gradient[17] = fault;
                assert_eq!(
                    score(gradient),
                    OracleStatus::Fail,
                    "{} fault {fault}",
                    case.case_id
                );
            }
        }

        let attributes = train_station::ReduceOptions::new(vec![1], false).encode();
        let inputs = [vec![NAN, 1.0, 2.0, 3.0]];
        let expected = if family == "min" {
            vec![NAN, NAN, 0.5, 0.0]
        } else {
            vec![NAN, NAN, 0.0, 0.5]
        };

        let score = |gradient: Vec<f32>| {
            score_vjp(
                family,
                &inputs,
                &[vec![2, 2]],
                &attributes,
                &[1.0, 0.5],
                &[Some(gradient)],
                &[true],
            )
            .status()
        };

        assert_eq!(score(expected.clone()), OracleStatus::Pass);

        let mut faulty = expected;
        faulty[if family == "min" { 2 } else { 3 }] += 16.0 * f32::EPSILON;
        assert_eq!(score(faulty), OracleStatus::Fail);
    }
}
