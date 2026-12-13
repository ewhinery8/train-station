//! The proof that a program learned: the final check on held-out episodes, the learning curve
//! series and the host line. Every RL program ends with [`ensure_near_optimum`].
use std::time::Instant;

use crate::rl::evaluation::{Comparison, Evaluation};
use crate::{ExampleError, Point, Report};

/// How far the trained optimality ratio must exceed the random and the untrained policy's.
pub const RATIO_MARGIN: f32 = 0.3;

/// The standard final check against the environment's optimum: fails unless the trained policy
/// reaches an optimality ratio of at least `floor` on the held-out episodes and beats both
/// `references` (random and untrained, compared on the same episodes) by [`RATIO_MARGIN`] in
/// ratio and by delivery rate.
pub fn ensure_near_optimum(
    trained: &Comparison,
    references: [&Comparison; 2],
    floor: f32,
) -> Result<(), ExampleError> {
    let beaten = references.iter().all(|other| {
        trained.ratio >= other.ratio + RATIO_MARGIN
            && trained.evaluation.delivery_rate > other.evaluation.delivery_rate
    });
    if trained.ratio >= floor && beaten {
        return Ok(());
    }
    Err(ExampleError::Check(format!(
        "the trained policy did not learn: held-out optimality ratio {:.3} must reach {floor} and \
         exceed random {:.3} and untrained {:.3} by {RATIO_MARGIN}, with a higher delivery rate",
        trained.ratio, references[0].ratio, references[1].ratio
    )))
}

/// Adds the held-out return and delivery rate of `step` to the metric series.
pub fn record_evaluation(
    report: &mut Report,
    (step, held_out): (u64, &Evaluation),
) -> Result<(), ExampleError> {
    let series = [
        ("held_out_return", held_out.mean_return),
        ("held_out_delivery", held_out.delivery_rate),
    ];
    series
        .into_iter()
        .try_for_each(|(name, value)| report.metric(name, Point { step, value }))
}

/// Header of the learning-curve rows [`curve_row`] prints.
pub const CURVE_HEADER: &str = "    step   return  optimal  ratio delivery  steps";

/// One learning-curve row, the same in every algorithm program: the step (iteration or
/// environment steps), the mean discounted return, the optimal return, the optimality ratio, the
/// delivery rate and the mean episode length, all on the held-out episodes.
pub fn curve_row(step: u64, comparison: &Comparison) -> String {
    format!(
        "{step:>8} {:>8.3} {:>8.3} {:>6.3} {:>8.3} {:>6.1}",
        comparison.policy_return,
        comparison.optimal_return,
        comparison.ratio,
        comparison.evaluation.delivery_rate,
        comparison.evaluation.mean_steps,
    )
}

/// Adds the held-out series of `comparison` at `step`: the two of [`record_evaluation`] plus the
/// discounted return, the optimal return, the ratio and the regret.
pub fn record_comparison(
    report: &mut Report,
    (step, comparison): (u64, &Comparison),
) -> Result<(), ExampleError> {
    record_evaluation(report, (step, &comparison.evaluation))?;
    let series = [
        ("held_out_discounted_return", comparison.policy_return),
        ("optimal_return", comparison.optimal_return),
        ("optimality_ratio", comparison.ratio),
        ("regret", comparison.regret),
    ];
    series
        .into_iter()
        .try_for_each(|(name, value)| report.metric(name, Point { step, value }))
}

/// `host: elapsed 3m12s, profile debug`: both numbers depend on the machine and the build.
pub fn host_line(started: Instant) -> String {
    let seconds = started.elapsed().as_secs();
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    format!(
        "host: elapsed {}m{}s, profile {profile}",
        seconds / 60,
        seconds % 60
    )
}
