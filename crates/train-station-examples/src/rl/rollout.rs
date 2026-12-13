//! What PPO learns from: a fixed-length rollout collected under `no_grad`, the generalized
//! advantage estimate (GAE) over it, the advantage normalization and the health statistics of
//! an update.
//!
//! Every per-sample Tensor is `[steps * lanes, k]`, step-major: row `t * lanes + e` is lane `e`
//! at step `t`. A step is a contiguous `narrow` of rows and a minibatch is an `index_select`.
use std::fmt;

use train_station::{F32_DTYPE, Tensor, TensorError, no_grad};

use crate::rl::env::Environment;
use crate::rl::evaluation::Comparison;
use crate::rl::evaluation::EpisodeLog;
use crate::rl::proof::{curve_row, record_comparison};
use crate::{ExampleError, Point, Report};

/// Added to the advantage standard deviation before dividing.
pub const ADVANTAGE_EPSILON: f32 = 1e-8;

/// One collected rollout. Every Tensor is detached and evaluated; none holds a graph, so
/// `log_probs` and `values` are the numbers the behavior policy produced, not functions of the
/// parameters being trained.
#[derive(Clone, Debug)]
pub struct Rollout {
    pub steps: usize,
    pub lanes: usize,
    /// `[S * N, O]` observation each action was taken from.
    pub observations: Tensor,
    /// `[S * N, 1]` I64 index or `[S * N, D]` F32 vector, exactly as the policy drew it (the
    /// environment clamps a continuous action; the policy density uses the unclamped draw).
    pub actions: Tensor,
    pub rewards: Tensor,
    /// Log probability of each action under the policy that drew it.
    pub log_probs: Tensor,
    /// Critic value of each observation when it was collected.
    pub values: Tensor,
    /// Critic value of each step's final (pre-reset) observation.
    pub final_values: Tensor,
    /// `[S * N, 1]` Bool: the lane delivered.
    pub terminated: Tensor,
    /// `[S * N, 1]` Bool: the lane reached the time limit.
    pub truncated: Tensor,
}

/// Detached advantages and return targets, both `[S * N, 1]`.
#[derive(Clone, Debug)]
pub struct Advantages {
    pub advantages: Tensor,
    pub returns: Tensor,
}

impl Advantages {
    /// The smallest and the largest advantage, read once on the host.
    pub fn range(&self) -> Result<(f32, f32), TensorError> {
        Ok((
            self.advantages.min()?.item::<f32>()?,
            self.advantages.max()?.item::<f32>()?,
        ))
    }
}

/// Steps `environment` for `steps` steps, recording every step in `log` (the first pair). `act` maps the
/// observation to `(action, log_prob, value)`; `value` maps the final observations of all steps
/// to values in one batch. Both run under `no_grad`, and each step's outputs are evaluated, so
/// the deferred history never spans more than one step.
pub fn collect_rollout<A, V>(
    (environment, log): (&mut Environment, &mut EpisodeLog),
    steps: usize,
    (mut act, value): (A, V),
) -> Result<Rollout, ExampleError>
where
    A: FnMut(&Tensor) -> Result<(Tensor, Tensor, Tensor), ExampleError>,
    V: Fn(&Tensor) -> Result<Tensor, ExampleError>,
{
    let _guard = no_grad();
    // observation, action, reward, log probability, value, final observation, terminated, truncated
    let mut columns: [Vec<Tensor>; 8] = Default::default();
    let mut observation = environment.observation()?;

    for _ in 0..steps {
        let (action, log_prob, now) = act(&observation)?;
        let step = environment.step(&action)?;
        log.record(&step)?;
        for tensor in [&action, &log_prob, &now] {
            tensor.eval()?;
        }

        let kept = [
            observation,
            action,
            step.reward,
            log_prob,
            now,
            step.final_observation,
            step.terminated,
            step.truncated,
        ];
        for (column, tensor) in columns.iter_mut().zip(kept) {
            column.push(tensor);
        }
        observation = step.next_observation;
    }

    let join = |column: &[Tensor]| Tensor::concatenate(&column.iter().collect::<Vec<_>>(), 0);
    let [
        observations,
        actions,
        rewards,
        log_probs,
        values,
        finals,
        terminated,
        truncated,
    ] = columns.map(|column| join(&column));
    let final_values = value(&finals?)?;
    final_values.eval()?;

    Ok(Rollout {
        steps,
        lanes: environment.lanes(),
        observations: observations?,
        actions: actions?,
        rewards: rewards?,
        log_probs: log_probs?,
        values: values?,
        final_values,
        terminated: terminated?,
        truncated: truncated?,
    })
}

/// Generalized advantage estimation in a reverse loop over the rollout's steps. With
/// `ended = terminated or truncated`:
///
/// `delta_t = r_t + discount (1 - terminated_t) V(final_t) - V_t` and
/// `A_t = delta_t + discount smoothing (1 - ended_t) A_{t+1}`; returns are `A + V`.
///
/// A delivery bootstraps nothing; a time limit bootstraps the value of the final pre-reset
/// observation; both boundaries stop the recursion, so no advantage reads the next episode. The
/// last step of a rollout cut mid-episode bootstraps its final observation and carries no
/// advantage from beyond the rollout.
pub fn generalized_advantage(
    rollout: &Rollout,
    discount: f32,
    smoothing: f32,
) -> Result<Advantages, TensorError> {
    let _guard = no_grad();
    let lanes = rollout.lanes;
    let mut carried = Tensor::zeros(&[lanes, 1])?;
    let mut collected = Vec::with_capacity(rollout.steps);

    for step in (0..rollout.steps).rev() {
        let at = |tensor: &Tensor| tensor.narrow(0, (step * lanes) as i64, lanes);
        let (terminated, truncated) = (at(&rollout.terminated)?, at(&rollout.truncated)?);
        let ended = terminated.logical_or(&truncated)?.cast(&F32_DTYPE)?;
        let alive = terminated.cast(&F32_DTYPE)?.neg()?.add_scalar(1.0f32)?;

        let bootstrap = at(&rollout.final_values)?
            .mul(&alive)?
            .mul_scalar(discount)?;
        let delta = at(&rollout.rewards)?
            .add(&bootstrap)?
            .sub(&at(&rollout.values)?)?;
        let continues = ended.neg()?.add_scalar(1.0f32)?;
        let advantage = delta.add(&carried.mul(&continues)?.mul_scalar(discount * smoothing)?)?;

        advantage.eval()?;
        carried = advantage.clone();
        collected.push(advantage);
    }

    collected.reverse();
    let advantages = Tensor::concatenate(&collected.iter().collect::<Vec<_>>(), 0)?;
    let returns = advantages.add(&rollout.values)?;
    advantages.eval()?;
    returns.eval()?;
    Ok(Advantages {
        advantages,
        returns,
    })
}

/// `(a - mean(a)) / (std(a) + ADVANTAGE_EPSILON)` over the whole rollout with the population
/// standard deviation, so a constant advantage becomes exactly zero.
pub fn normalize_advantages(advantages: &Tensor) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let centered = advantages.sub(&advantages.mean()?)?;
    let deviation = centered.square()?.mean()?.sqrt()?;
    centered.div(&deviation.add_scalar(ADVANTAGE_EPSILON)?)
}

/// How well the critic predicted the returns: `1 - Var(returns - values) / Var(returns)` as a
/// rank-0 Tensor. 1 is perfect, 0 is no better than the mean return, below 0 is worse.
pub fn explained_variance(values: &Tensor, returns: &Tensor) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let residual = returns.sub(values)?.var()?;
    residual
        .div(&returns.var()?.add_scalar(ADVANTAGE_EPSILON)?)?
        .neg()?
        .add_scalar(1.0f32)
}

/// Two PPO health numbers of a minibatch as a `[2]` Tensor: the approximate KL divergence
/// `mean(-log ratio)` between the old and the new policy, and the fraction of samples whose
/// ratio left `[1 - clip, 1 + clip]`.
pub fn policy_drift(ratio: &Tensor, clip: f32) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let divergence = ratio.log()?.neg()?.mean()?;
    let outside = ratio
        .sub_scalar(1.0f32)?
        .abs()?
        .gt(&Tensor::scalar(clip)?)?;
    Tensor::stack(&[&divergence, &outside.cast(&F32_DTYPE)?.mean()?], 0)
}

/// Averages over one update of PPO's health statistics, all host values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Health {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    /// Approximate KL divergence between the old and the new policy.
    pub kl: f32,
    /// Fraction of samples whose probability ratio left the clip interval.
    pub clip_fraction: f32,
    /// How well the critic predicted the returns (see [`explained_variance`]).
    pub explained_variance: f32,
}

impl fmt::Display for Health {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            policy_loss,
            value_loss,
            entropy,
            kl,
            clip_fraction,
            explained_variance,
        } = *self;
        write!(
            formatter,
            "policy {policy_loss:.4} value {value_loss:.4} entropy {entropy:.3} KL {kl:.4} clip {clip_fraction:.3} EV {explained_variance:.3}"
        )
    }
}

impl Health {
    /// The averages of five per-pass `totals` (policy loss, value loss, entropy, KL, clip
    /// fraction) over `passes`, with the critic's `explained_variance`.
    pub fn averaged(totals: [f32; 5], passes: f32, explained_variance: f32) -> Self {
        let [policy_loss, value_loss, entropy, kl, clip_fraction] = totals.map(|sum| sum / passes);
        Self {
            policy_loss,
            value_loss,
            entropy,
            kl,
            clip_fraction,
            explained_variance,
        }
    }

    /// One learning-curve point: prints the held-out row of `comparison` with these statistics
    /// behind it, and records both as metric series at `step`.
    pub fn log(
        &self,
        report: &mut Report,
        (step, comparison): (u64, &Comparison),
    ) -> Result<(), ExampleError> {
        report.line(format_args!("{} | {self}", curve_row(step, comparison)))?;
        record_comparison(report, (step, comparison))?;
        for (series, value) in [
            ("entropy", self.entropy),
            ("kl", self.kl),
            ("explained_variance", self.explained_variance),
        ] {
            report.metric(series, Point { step, value })?;
        }
        Ok(())
    }
}

/// Splits `--lambda <value>`, the GAE smoothing, off the command line: the value (0.95 without
/// the flag) and the remaining arguments. 0 is the one-step TD advantage, 1 Monte-Carlo returns
/// minus the value, and anything between trades bias for variance.
pub fn take_smoothing(arguments: Vec<String>) -> Result<(f32, Vec<String>), ExampleError> {
    let mut lambda = 0.95;
    let (mut rest, mut arguments) = (Vec::new(), arguments.into_iter());
    while let Some(argument) = arguments.next() {
        if argument != "--lambda" {
            rest.push(argument);
            continue;
        }
        let value = arguments.next().and_then(|text| text.parse::<f32>().ok());
        lambda = value
            .filter(|lambda| (0.0..=1.0).contains(lambda))
            .ok_or_else(|| ExampleError::Argument("--lambda needs a number in [0, 1]".into()))?;
    }
    Ok((lambda, rest))
}

/// One minibatch's `[policy loss, value loss, entropy, KL, clip fraction]` as a `[5]` Tensor,
/// ready to add up over an epoch.
pub fn minibatch_health(
    losses: [&Tensor; 3],
    ratio: &Tensor,
    clip: f32,
) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let [policy, value, entropy] = losses.map(Tensor::detach);
    let losses = Tensor::stack(&[&policy, &value, &entropy], 0)?;
    Tensor::concatenate(&[&losses, &policy_drift(&ratio.detach(), clip)?], 0)
}
