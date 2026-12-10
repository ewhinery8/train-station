//! S17.24 F64 logaddexp's native cancellation envelope. This is separate from
//! the candidate's unchanged output-relative certified accuracy target.

use super::super::eval_broadcast::{broadcast_shape, for_each_broadcast};
use super::super::{DoubleDouble, OracleStatus, logaddexp_certified, score_targets};
use super::{ForwardTargets, Target, WideOperand, forward_targets, non_finite};
use crate::correctness::{CheckStatus, ComparisonMetrics, ComparisonOutcome, compare_structure};
use crate::worker::EncodedTensor;

fn native_targets(operands: &[WideOperand]) -> Option<ForwardTargets> {
    if operands.len() != 2 || operands.iter().any(|input| !input.wide) {
        return None;
    }
    let shapes = operands
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let mut targets = Vec::new();

    for_each_broadcast(&shapes, |_, left, right| {
        let left = operands[0].values[left];
        let right = operands[1].values[right];
        let (value, uncertainty) = logaddexp_certified(left, right);

        if let Some(class) = non_finite(value) {
            targets.push(Target::Class(class));
            return;
        }

        let maximum = left.max(right);
        let gap = (left - right).abs();
        let decay = (-gap).exp();
        let correction = decay.ln_1p();

        // The derivative of log1p(exp(-d)) has magnitude decay/(1+decay).
        // Its gap-error term tends to zero for an overflowed gap, not Inf*0.
        let gap_error = if gap.is_infinite() {
            0.0
        } else {
            gap * decay / (1.0 + decay)
        };

        let norm = maximum.abs() + correction.abs() + gap_error;

        if norm == 0.0 {
            // The raw native formula adds +0 even when maximum is -0.
            targets.push(Target::Bits((maximum + correction).to_bits()));
        } else {
            // Pinned BinaryOpsKernel: subtraction, abs, exp_u10, log1p_u10,
            // addition. Sixteen roundings cover the two one-ULP functions,
            // host-F64 evaluation and IEEE steps including their cross terms.
            targets.push(Target::Bounded {
                exact: DoubleDouble::from_f64(value),
                // The floor supplies eight F64 subnormal steps for primitive underflow.
                abs_sum: norm.max(f64::MIN_POSITIVE) + uncertainty / (8.0 * f64::EPSILON),
                depth: 16,
                f32_depth: 0,
            });
        }
    });

    Some(ForwardTargets {
        targets,
        narrow: false,
    })
}

fn failed(reason: &str) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        reason: Some(reason.into()),
        metrics: None,
    }
}

pub(in crate::correctness) fn compare_logaddexp_f64(
    operands: &[WideOperand],
    raw: (&[EncodedTensor], &[EncodedTensor]),
) -> ComparisonOutcome {
    let structure = compare_structure(raw.0, raw.1);
    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    if raw.0.len() != 1 {
        return failed("logaddexp output arity mismatch");
    }

    let shapes = operands
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let shape = broadcast_shape(&shapes)
        .into_iter()
        .map(|extent| extent as u64)
        .collect::<Vec<_>>();

    if raw.0[0].shape() != shape {
        return failed("logaddexp output shape differs from its broadcast contract");
    }

    let Some(strict) = forward_targets("logaddexp_f64", operands) else {
        return failed("missing candidate logaddexp target");
    };

    let candidate = score_targets(&strict.targets, raw.0[0].bytes(), false);
    if candidate.status != OracleStatus::Pass {
        return failed("candidate logaddexp failed the unchanged certified accuracy bound");
    }

    let Some(native) = native_targets(operands) else {
        return failed("unmodeled native logaddexp operands");
    };

    let reference = score_targets(&native.targets, raw.1[0].bytes(), false);
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut sum_sq = 0.0;
    let mut count = 0;

    for (candidate, reference) in raw.0[0]
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .zip(raw.1[0].bytes().as_chunks::<8>().0)
    {
        let candidate = f64::from_le_bytes(*candidate);
        let reference = f64::from_le_bytes(*reference);

        if reference == 0.0 && reference.is_sign_negative() {
            return failed("native logaddexp zero sign differs from the final addition");
        }

        if candidate.is_finite() && reference.is_finite() {
            let absolute = (candidate - reference).abs();
            max_abs = max_abs.max(absolute);
            max_rel = max_rel.max(absolute / reference.abs().max(1.0e-300));
            sum_sq += absolute * absolute;
            count += 1;
        }
    }

    let status = if reference.status == OracleStatus::Pass {
        CheckStatus::Pass
    } else {
        CheckStatus::Fail
    };

    let rms = if count == 0 {
        0.0
    } else {
        (sum_sq / f64::from(count)).sqrt()
    };

    let finite = max_abs.is_finite() && max_rel.is_finite() && rms.is_finite();
    let reason = (reference.status != OracleStatus::Pass)
        .then(|| "native logaddexp outside the source-conditioned cancellation bound".to_string());
    let reason = if finite {
        reason
    } else {
        let notice =
            "native_relation=f64-logaddexp-conditioned-depth16-v1 raw_metrics=nonfinite-omitted";
        Some(reason.map_or_else(
            || notice.to_string(),
            |reason| format!("{reason}; {notice}"),
        ))
    };

    ComparisonOutcome {
        status,
        reason,
        metrics: finite.then_some(ComparisonMetrics {
            max_abs,
            max_rel,
            rms,
            mismatches: u64::from(status == CheckStatus::Fail),
        }),
    }
}
