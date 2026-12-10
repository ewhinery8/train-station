//! The `logaddexp` evidence: the independent oracle against 160-digit Decimal rows, the
//! real score gates against the 9 October arithmetic on unequal pairs near the zero crossing,
//! and sweeps through the public Tensor API on every ISA.
//!
//! The rows come from the maintainers' `ts97-logaddexp/make_fixtures.py` evidence script
//! (not in the repository; pure Python `decimal`; no libm, no shared code with the oracle or
//! the kernel).
//! `TS97_SWEEP_SCALE=<n>` multiplies the sweep densities for closing evidence.

use train_station::{BackwardOptions, Runtime, Tensor};

use super::super::{
    OracleStatus, SignedZeroRule, evaluate_forward, evaluate_vjp, score_forward, ulp_distance,
};
use crate::correctness::oracle::tests::logaddexp_rows::ROWS;
use crate::correctness::oracle::tests::test_support::sweep_knob;

/// Forward ULP limit of the step contract (the gate in `score_elementwise`).
pub(in super::super) const FORWARD_MAX_ULP: u32 = 1;
/// Smallest negative `larger` operand the exhaustive search covers: `-0.7` is below `-ln 2`.
pub(in super::super) const SEARCH_LOWER: u32 = 0x8000_0001;
pub(in super::super) const SEARCH_UPPER: u32 = 0xbf33_3333;

pub(in super::super) fn scale() -> usize {
    sweep_knob("TS97_SWEEP_SCALE", 1)
}

pub(in super::super) fn forward(runtime: &Runtime, left: &[f32], right: &[f32]) -> Vec<f32> {
    runtime.enter(|| {
        Tensor::from_slice(left)
            .unwrap()
            .logaddexp(&Tensor::from_slice(right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

pub(in super::super) fn gradients(
    runtime: &Runtime,
    operands: (&[f32], &[f32]),
    seed: &[f32],
) -> [Vec<f32>; 2] {
    let (left, right) = operands;

    runtime.enter(|| {
        let first = Tensor::from_slice(left)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let second = Tensor::from_slice(right)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        first
            .logaddexp(&second)
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(seed).unwrap()))
            .unwrap();

        [
            first.grad().unwrap().to_vec::<f32>().unwrap(),
            second.grad().unwrap().to_vec::<f32>().unwrap(),
        ]
    })
}

pub(in super::super) fn oracle_forward(left: &[f32], right: &[f32]) -> Vec<f64> {
    let shape = vec![left.len()];
    evaluate_forward(
        "logaddexp",
        &[left.to_vec(), right.to_vec()],
        &[shape.clone(), shape],
        &[],
    )
    .expect("oracle")
    .values
}

pub(in super::super) fn oracle_gradients(
    left: &[f32],
    right: &[f32],
    seed: &[f32],
) -> Vec<Vec<f64>> {
    let shape = vec![left.len()];
    evaluate_vjp(
        "logaddexp",
        &[left.to_vec(), right.to_vec()],
        &[shape.clone(), shape],
        seed,
        &[],
    )
    .expect("vjp oracle")
}

#[test]
fn oracle_rounds_to_the_decimal_rows_and_names_one_f32() {
    for row in ROWS {
        let inputs = [vec![f32::from_bits(row[0])], vec![f32::from_bits(row[1])]];
        let shapes = [vec![1], vec![1]];
        let oracle = evaluate_forward("logaddexp", &inputs, &shapes, &[]).expect("oracle");
        let (value, band) = (oracle.values[0], oracle.uncertainty[0]);

        assert_eq!((value - band) as f32, (value + band) as f32, "{row:08x?}");
        assert_eq!((value as f32).to_bits(), row[2], "{row:08x?}");

        let gradient = evaluate_vjp("logaddexp", &inputs, &shapes, &[1.0], &[]).expect("vjp");

        for (slot, expected) in [(0, row[3]), (1, row[4])] {
            let distance = ulp_distance(
                gradient[slot][0] as f32,
                f32::from_bits(expected),
                SignedZeroRule::Ignore,
            );
            assert!(
                distance.is_some_and(|ulp| ulp <= 1),
                "{row:08x?} slot {slot}"
            );
        }
    }
}

/// The 9 October evaluation: one f64 `larger + ln_1p(exp(-gap))` rounded to f32.
fn nine_october(left: f32, right: f32) -> f32 {
    let (left, right) = (f64::from(left), f64::from(right));
    (left.max(right) + (-(left - right).abs()).exp().ln_1p()) as f32
}

/// Unequal operands near the zero crossing: the cancelled formula is hundreds of ULPs off, the
/// real `score_forward` gate rejects it, and it accepts the Decimal value with 0 ULP.
#[test]
fn nine_october_arithmetic_fails_the_real_forward_gate_on_unequal_pairs() {
    let review = [
        (0xbc62_5145u32, 0xc089_3fa8u32, 0xa881_91c0u32),
        (0xbe4f_7861, 0xbfd9_1915, 0x2ac7_8177),
        (0xbef2_10a7, 0xbf79_e922, 0xab88_d2d5),
    ];

    let mut worst = 0;

    for (left, right, truth) in review {
        let inputs = [vec![f32::from_bits(left)], vec![f32::from_bits(right)]];
        let shapes = [vec![1], vec![1]];

        let score =
            |candidate: f32| score_forward("logaddexp", &inputs, &shapes, &[], &[candidate], None);

        let exact = score(f32::from_bits(truth));
        assert_eq!(exact.status(), OracleStatus::Pass);
        assert_eq!(exact.max_ulp(), Some(0));

        let neighbor = score(f32::from_bits(truth + 1));
        assert_eq!(neighbor.status(), OracleStatus::Pass);
        assert_eq!(neighbor.max_ulp(), Some(1));

        let mutant = score(nine_october(inputs[0][0], inputs[1][0]));
        assert_eq!(
            mutant.status(),
            OracleStatus::Fail,
            "{left:08x} {right:08x}"
        );
        assert!(
            mutant.max_ulp().unwrap_or(0) > 100,
            "{left:08x} {right:08x}"
        );

        worst = worst.max(mutant.max_ulp().unwrap_or(0));
    }

    assert!(worst >= 448, "the review's worst pair reaches {worst} ULP");
}

/// The cancelled formula on every row of the near-zero band, each failing or passing through
/// the real gate exactly when it is more than one ULP from the Decimal value.
#[test]
fn the_real_gate_agrees_with_the_decimal_distance_for_the_cancelled_formula() {
    let mut failures = 0;

    for row in ROWS {
        let (left, right) = (f32::from_bits(row[0]), f32::from_bits(row[1]));
        let mutant = nine_october(left, right);
        let distance = ulp_distance(mutant, f32::from_bits(row[2]), SignedZeroRule::Ignore);

        let report = score_forward(
            "logaddexp",
            &[vec![left], vec![right]],
            &[vec![1], vec![1]],
            &[],
            &[mutant],
            None,
        );

        let expected_fail = distance.is_none_or(|ulp| ulp > FORWARD_MAX_ULP);
        assert_eq!(
            report.status() == OracleStatus::Fail,
            expected_fail,
            "{row:08x?}"
        );

        failures += usize::from(expected_fail);
    }

    assert!(
        failures >= 20,
        "{failures} rows expose the cancelled formula"
    );
}

/// The nearest f32 to the root partner of `larger`: `ln(1 - exp(larger))`, below `larger`.
pub(in super::super) fn root_partner(larger: f32) -> f32 {
    let value = f64::from(larger);
    let partner = (-value.exp_m1()).ln() as f32;

    if partner > larger { larger } else { partner }
}

/// `count` representable steps from `value`, away from zero when positive.
pub(in super::super) fn step(value: f32, count: i32) -> f32 {
    let bits = value.to_bits() as i64
        + if value.is_sign_negative() {
            count
        } else {
            -count
        } as i64;

    f32::from_bits(bits as u32)
}

#[test]
fn f64_forward_uses_the_independent_certified_oracle() {
    use super::super::ddouble::DoubleDouble;
    use super::super::f64_score::score_targets;
    use super::super::f64_targets::Target;

    let left = [
        0.0f64,
        -std::f64::consts::LN_2,
        -0.25,
        -0.5,
        1.0,
        -1000.0,
        700.0,
    ];
    let right = [
        0.0f64,
        -std::f64::consts::LN_2,
        -1.5,
        -1.0,
        -2.0,
        -1001.0,
        -700.0,
    ];

    let values = Tensor::from_slice(&left)
        .unwrap()
        .logaddexp(&Tensor::from_slice(&right).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for ((value, left), right) in values.into_iter().zip(left).zip(right) {
        let (expected, uncertainty) = super::super::logaddexp_ref::logaddexp_certified(left, right);

        // Sixteen F64 roundings plus the certified oracle's absolute uncertainty.
        let target = Target::Bounded {
            exact: DoubleDouble::from_f64(expected),
            abs_sum: expected.abs() + uncertainty / (8.0 * f64::EPSILON),
            depth: 16,
            f32_depth: 0,
        };

        let score = score_targets(&[target], &value.to_le_bytes(), false);
        assert_eq!(
            score.status,
            OracleStatus::Pass,
            "({left}, {right}): {score:?}"
        );

        let faulty = (expected + 1.0e-6).to_le_bytes();
        assert_eq!(
            score_targets(&[target], &faulty, false).status,
            OracleStatus::Fail
        );
    }
}

#[test]
fn f64_seeded_vjp_matches_independent_logistic_weights() {
    let left_values = [0.0f64, -1.0, 3.0, -20.0, 20.0];
    let right_values = [0.0f64, 2.0, -4.0, 20.0, -20.0];
    let seeds = [1.0f64, -2.0, 0.25, 4.0, -0.5];

    let left = Tensor::from_slice(&left_values)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::from_slice(&right_values)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    left.logaddexp(&right)
        .unwrap()
        .backward_with(
            BackwardOptions::new()
                .with_seed(Tensor::from_slice(&seeds).unwrap())
                .with_retain(false),
        )
        .unwrap();

    for (tensor, sign) in [(&left, 1.0), (&right, -1.0)] {
        let gradient = tensor.grad().unwrap().to_vec::<f64>().unwrap();

        for index in 0..gradient.len() {
            let expected =
                seeds[index] / (1.0 + (sign * (right_values[index] - left_values[index])).exp());
            assert!((gradient[index] - expected).abs() <= 8.0 * f64::EPSILON * expected.abs());
        }
    }
}
