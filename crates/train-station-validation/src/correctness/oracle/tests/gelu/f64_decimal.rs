//! F64 extension of the Decimal GELU gate. These fixtures use mathematical constants,
//! a positive-term erf series and a stable logistic, independent of host libm and lane bodies.
//! Gauss-Legendre pi, Decimal sqrt/exp and the series were evaluated at 900 and 1000 digits;
//! both precisions produced identical high/low words and error scales in all 96 rows.
//! The series stops below 1e-850 relative to its positive sum. At |x|<=38 the
//! cancellation in erfc loses fewer than 316 decimal digits, leaving over 500 digits.
//! Normal two-word fixtures retain about 106 bits, including the derivative's zero crossing.
//!
//! The existing `f64_attr` 16/24-rounding, term-scaled bounds stay unchanged. This is
//! independent accuracy evidence; LibTorch parity remains a separate validation verdict.

use train_station::{BackwardOptions, Runtime, Tensor};

use super::{KINDS, Kind, f64_erf_rows, f64_tanh_rows};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_act::{
    gelu_erf_f64, gelu_erf_grad_f64, gelu_tanh_f64, gelu_tanh_grad_f64,
};
use crate::correctness::oracle::f64_score::{score_targets, ulp_f64};
use crate::correctness::oracle::f64_targets::{
    ROOT_TRIG_DEPTH, Target, WideOperand, forward_targets_with,
};
use crate::correctness::oracle::f64_vjp::vjp_targets_with;
use crate::correctness::oracle::tests::test_support::{Threading, isas};
use crate::correctness::oracle::types::OracleStatus;

fn rows(kind: Kind) -> &'static [[u64; 8]] {
    if kind.attributes[0] == 1 {
        f64_tanh_rows::ROWS
    } else {
        f64_erf_rows::ROWS
    }
}

fn target(row: &[u64; 8], gradient: bool) -> Target {
    let column = if gradient { 4 } else { 2 };
    let high = f64::from_bits(row[column]);

    if high == 0.0 {
        return Target::Bits(high.to_bits());
    }

    Target::Bounded {
        exact: DoubleDouble::two_sum(high, f64::from_bits(row[column + 1])),
        abs_sum: f64::from_bits(row[if gradient { 7 } else { 6 }]).max(f64::MIN_POSITIVE),
        depth: ROOT_TRIG_DEPTH + if gradient { 8 } else { 0 },
        f32_depth: 0,
    }
}

fn assert_score(targets: &[Target], values: &[f64], context: &str) {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let score = score_targets(targets, &bytes, false);

    assert_eq!(score.status, OracleStatus::Pass, "{context}: {score:?}");
}

fn candidate(runtime: &Runtime, kind: Kind, rows: &[[u64; 8]]) -> (Vec<f64>, Vec<f64>) {
    runtime.enter(|| {
        let values: Vec<_> = rows.iter().map(|row| f64::from_bits(row[0])).collect();
        let seeds: Vec<_> = rows.iter().map(|row| f64::from_bits(row[1])).collect();
        let input = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = input.gelu(kind.approximate).unwrap();
        let forward = output.to_vec::<f64>().unwrap();

        output
            .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(&seeds).unwrap()))
            .unwrap();

        (forward, input.grad().unwrap().to_vec::<f64>().unwrap())
    })
}

#[test]
fn f64_gelu_oracle_and_decimal_references_agree() {
    for kind in KINDS {
        let rows = rows(kind);
        let values: Vec<_> = rows.iter().map(|row| f64::from_bits(row[0])).collect();
        let seeds: Vec<_> = rows.iter().map(|row| f64::from_bits(row[1])).collect();
        let operand = WideOperand {
            shape: vec![values.len()],
            values: values.clone(),
            wide: true,
        };
        let mut forward = Vec::new();
        let mut gradient = Vec::new();

        for (&value, &seed) in values.iter().zip(&seeds) {
            let (result, derivative) = if kind.attributes[0] == 1 {
                (gelu_tanh_f64(value), gelu_tanh_grad_f64(value, seed))
            } else {
                (gelu_erf_f64(value), gelu_erf_grad_f64(value, seed))
            };

            forward.push(result);
            gradient.push(derivative);
        }

        let forward_targets: Vec<_> = rows.iter().map(|row| target(row, false)).collect();
        let gradient_targets: Vec<_> = rows.iter().map(|row| target(row, true)).collect();

        assert_score(&forward_targets, &forward, kind.name);
        assert_score(&gradient_targets, &gradient, kind.name);

        // Exercise the production scorer too, using Decimal rather than the host as input.
        let decimal_forward: Vec<_> = rows.iter().map(|row| f64::from_bits(row[2])).collect();
        let decimal_gradient: Vec<_> = rows.iter().map(|row| f64::from_bits(row[4])).collect();
        let forward_targets =
            forward_targets_with("gelu_f64", std::slice::from_ref(&operand), &kind.attributes)
                .unwrap();
        let gradient_targets =
            vjp_targets_with("gelu_f64", &[operand], &seeds, &kind.attributes).unwrap();

        assert_score(&forward_targets.targets, &decimal_forward, kind.name);
        assert_score(&gradient_targets[0].targets, &decimal_gradient, kind.name);
    }
}

#[test]
#[allow(clippy::print_stderr)]
fn f64_gelu_decimal_forward_and_seeded_vjp_hold_across_isas_and_tails() {
    for kind in KINDS {
        for count in [1, 3, 7, 9, 33, 48] {
            let rows = &rows(kind)[..count];
            let forward_targets: Vec<_> = rows.iter().map(|row| target(row, false)).collect();
            let gradient_targets: Vec<_> = rows.iter().map(|row| target(row, true)).collect();
            let mut baseline = None;

            for (label, runtime) in isas(Threading::CallerOnly) {
                let (forward, gradient) = candidate(&runtime, kind, rows);
                assert_score(&forward_targets, &forward, kind.name);
                assert_score(&gradient_targets, &gradient, kind.name);

                let maximum = forward
                    .iter()
                    .zip(rows)
                    .map(|(&actual, row)| ulp_f64(actual, f64::from_bits(row[2])))
                    .max()
                    .unwrap();
                assert!(
                    maximum
                        <= crate::correctness::oracle::tests::f64_sweep::ulp_bound("gelu_f64")
                            .unwrap()
                );

                if count == 48 {
                    eprintln!(
                        "gelu_f64 {} {label}: Decimal rows={count}, maximum ULP={maximum}",
                        kind.name
                    );
                }

                let bits: Vec<_> = forward
                    .iter()
                    .chain(&gradient)
                    .map(|value| value.to_bits())
                    .collect();

                if let Some(expected) = &baseline {
                    assert_eq!(&bits, expected, "{} {label} count={count}", kind.name);
                } else {
                    baseline = Some(bits);
                }
            }
        }
    }
}

#[test]
fn f64_gelu_decimal_checker_rejects_cancelled_tails_and_wrong_seeds() {
    for kind in KINDS {
        let bound = crate::correctness::oracle::tests::f64_sweep::ulp_bound("gelu_f64").unwrap();
        let ordinary = rows(kind)
            .iter()
            .find(|row| f64::from_bits(row[0]) == 1.0)
            .unwrap();
        let value = f64::from_bits(ordinary[2]);
        let faulty = f64::from_bits(ordinary[2] + u64::from(bound) + 1);

        assert!(ulp_f64(faulty, value) > bound);

        // The -8 tail is nonzero in both forms, whereas 1+tanh/erf cancels to zero.
        let row = rows(kind)
            .iter()
            .find(|row| f64::from_bits(row[0]) == -8.0)
            .unwrap();
        let forward = target(row, false);
        let gradient = target(row, true);
        let rejected =
            |target, value: f64| score_targets(&[target], &value.to_le_bytes(), false).status;

        assert_eq!(
            rejected(forward, 0.0),
            OracleStatus::Fail,
            "{} tail",
            kind.name
        );
        assert_eq!(rejected(forward, f64::NAN), OracleStatus::Fail);
        assert_eq!(
            rejected(gradient, -f64::from_bits(row[4])),
            OracleStatus::Fail
        );
        assert_eq!(rejected(gradient, 0.0), OracleStatus::Fail);

        let row = rows(kind)
            .iter()
            .find(|row| f64::from_bits(row[0]).to_bits() == (-0.0f64).to_bits())
            .unwrap();

        assert_eq!(rejected(target(row, false), 0.0), OracleStatus::Fail);
    }
}
