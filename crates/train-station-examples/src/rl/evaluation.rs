//! Measuring a policy: running statistics of training episodes ([`EpisodeLog`]) and a held-out
//! evaluation on fixed start and pickup draws ([`evaluate`]).
use std::fmt;

use train_station::{F32_DTYPE, IntegerRange, Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::data::Stream;
use crate::rl::config::{ActionMode, Config, EVALUATION_SEED, Motion};
use crate::rl::env::{Environment, StepResult};
use crate::rl::optimum::{
    Kind, Reference, held_out_starts, mean_optimal_return, mean_optimal_steps, optimum_for,
    reference_policy, solvable_fraction,
};
use crate::rl::world::World;

/// Episodes per evaluation: one first episode per lane, drawn from [`EVALUATION_SEED`], which
/// training never uses. A count fixed by the protocol, so results compare across machines; it
/// does not depend on core count or speed. 128 episodes put the standard error of a delivery rate
/// near 0.9 at 0.027 (`sqrt(0.9 * 0.1 / 128)`), small next to the gaps between algorithms.
pub const EVALUATION_LANES: usize = 128;
/// Seed of the random policy's stream, so every program shares one random reference.
pub const RANDOM_POLICY_SEED: u64 = 5;

/// Statistics of the episodes that ended since the last [`EpisodeLog::drain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeSummary {
    pub episodes: f32,
    /// Fraction of those episodes that ended in a delivery; 0 when none ended.
    pub delivery_rate: f32,
    pub mean_return: f32,
}

/// Running episode statistics kept in Tensors, so recording a step reads nothing on the host.
#[derive(Debug)]
pub struct EpisodeLog {
    /// `[N, 1]` return of each lane's episode so far.
    running_return: Tensor,
    /// `[3]` episodes ended, deliveries and the sum of their returns.
    totals: Tensor,
}

impl EpisodeLog {
    pub fn new(lanes: usize) -> Result<Self, TensorError> {
        Ok(Self {
            running_return: Tensor::zeros(&[lanes, 1])?,
            totals: Tensor::zeros(&[3])?,
        })
    }

    /// Adds one step. Only Tensor operations run; nothing is read on the host.
    pub fn record(&mut self, step: &StepResult) -> Result<(), TensorError> {
        let _guard = no_grad();
        let ended = step
            .terminated
            .logical_or(&step.truncated)?
            .cast(&F32_DTYPE)?;
        let running = self.running_return.add(&step.reward)?;
        let finished = running.mul(&ended)?;
        let delivered = step.delivered.cast(&F32_DTYPE)?;

        let counts = Tensor::stack(&[&ended.sum()?, &delivered.sum()?, &finished.sum()?], 0)?;
        self.totals = self.totals.add(&counts)?;
        self.running_return = running.mul(&ended.neg()?.add_scalar(1.0f32)?)?;
        self.totals.eval()?;
        self.running_return.eval()?;
        Ok(())
    }

    /// The statistics since the last drain, then a reset of the totals. This is the one host
    /// read; episodes still in progress keep their running return.
    pub fn drain(&mut self) -> Result<EpisodeSummary, TensorError> {
        let [episodes, delivered, return_sum] = self.totals.to_vec::<f32>()?[..] else {
            unreachable!("the totals tensor has three elements");
        };
        self.totals = Tensor::zeros(&[3])?;

        let per_episode = |total: f32| {
            if episodes > 0.0 {
                total / episodes
            } else {
                0.0
            }
        };
        Ok(EpisodeSummary {
            episodes,
            delivery_rate: per_episode(delivered),
            mean_return: per_episode(return_sum),
        })
    }
}

/// Result of [`evaluate`], over each lane's first episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation {
    /// Mean of the undiscounted episode returns.
    pub mean_return: f32,
    pub delivery_rate: f32,
    /// Step at which the first episode ended; the limit if it timed out.
    pub mean_steps: f32,
}

/// What each held-out lane's first episode did, in lane order: the same episodes as
/// [`held_out_starts`], so they pair with the references of a [`Target`].
#[derive(Clone, Debug, PartialEq)]
pub struct Episodes {
    /// Sum of the rewards.
    pub returns: Vec<f32>,
    /// Sum of `discount^t` times the reward of step `t`: what the learners maximize and what the
    /// optimum is computed for.
    pub discounted_returns: Vec<f32>,
    /// Step at which the episode ended; the limit if it timed out.
    pub steps: Vec<f32>,
    pub delivered: Vec<bool>,
}

impl Episodes {
    /// The means over the episodes.
    pub fn summary(&self) -> Evaluation {
        let delivered: Vec<f32> = self
            .delivered
            .iter()
            .map(|&flag| f32::from(u8::from(flag)))
            .collect();
        Evaluation {
            mean_return: mean_and_error(&self.returns).0,
            delivery_rate: mean_and_error(&delivered).0,
            mean_steps: mean_and_error(&self.steps).0,
        }
    }
}

/// Runs `policy` (observation to action) on [`EVALUATION_LANES`] fresh lanes of `world` for one
/// episode limit. The held-out part is the start and pickup draws (and the noise stream, which
/// does not depend on the policy); the world is the task and is the one used in training. A lane
/// counts only until its first episode ends, and the result is read from the host once.
pub fn run_held_out(
    world: &World,
    mut policy: impl FnMut(&Tensor) -> Result<Tensor, ExampleError>,
) -> Result<Episodes, ExampleError> {
    let _guard = no_grad();
    let config = world.config();
    let mut environment = Environment::new(world, EVALUATION_LANES, EVALUATION_SEED)?;
    let mut observation = environment.observation()?;
    let mut alive = Tensor::ones(&[EVALUATION_LANES, 1])?;
    // Per lane: return, discounted return, steps lived and deliveries.
    let mut totals = [
        Tensor::zeros(&[EVALUATION_LANES, 1])?,
        Tensor::zeros(&[EVALUATION_LANES, 1])?,
        Tensor::zeros(&[EVALUATION_LANES, 1])?,
        Tensor::zeros(&[EVALUATION_LANES, 1])?,
    ];
    let mut weight = 1.0f32;

    for _ in 0..config.episode_limit {
        let step = environment.step(&policy(&observation)?)?;
        let ended = step
            .terminated
            .logical_or(&step.truncated)?
            .cast(&F32_DTYPE)?;
        let earned = step.reward.mul(&alive)?;
        let delivered = step.delivered.cast(&F32_DTYPE)?.mul(&alive)?;

        let [returns, discounted, steps, deliveries] = &totals;
        totals = [
            returns.add(&earned)?,
            discounted.add(&earned.mul_scalar(weight)?)?,
            steps.add(&alive)?,
            deliveries.add(&delivered)?,
        ];
        weight *= config.discount;
        alive = alive.mul(&ended.neg()?.add_scalar(1.0f32)?)?;
        observation = step.next_observation;
        for tensor in totals.iter().chain([&alive]) {
            tensor.eval()?;
        }
    }

    let [returns, discounted, steps, deliveries] = &totals;
    let host = Tensor::stack(&[returns, discounted, steps, deliveries], 0)?.to_vec::<f32>()?;
    let [returns, discounted_returns, steps, deliveries] = std::array::from_fn(|index| {
        host[index * EVALUATION_LANES..(index + 1) * EVALUATION_LANES].to_vec()
    });
    Ok(Episodes {
        returns,
        discounted_returns,
        steps,
        delivered: deliveries.iter().map(|&count| count > 0.5).collect(),
    })
}

/// [`run_held_out`], reduced to means.
pub fn evaluate(
    world: &World,
    policy: impl FnMut(&Tensor) -> Result<Tensor, ExampleError>,
) -> Result<Evaluation, ExampleError> {
    Ok(run_held_out(world, policy)?.summary())
}

/// The best score of every held-out episode (see [`crate::rl::optimum`]), computed once per
/// world, and for glide worlds the shortest-path reference policy run in the real environment.
#[derive(Clone, Debug)]
pub struct Target {
    references: Vec<Reference>,
    reference_run: Option<Episodes>,
}

impl Target {
    /// Computes the optimum of the held-out episodes of `world`.
    pub fn new(world: &World) -> Result<Self, ExampleError> {
        let references = optimum_for(world, &held_out_starts(world)?)?;
        let reference_run = match world.config().motion {
            Motion::Glide => Some(run_held_out(world, reference_policy(world)?)?),
            Motion::Cell => None,
        };
        Ok(Self {
            references,
            reference_run,
        })
    }

    /// One reference per held-out episode, in lane order.
    #[inline]
    pub fn references(&self) -> &[Reference] {
        &self.references
    }

    /// What the optimum is: exact, a bound or a reference.
    #[inline]
    pub fn kind(&self) -> Kind {
        self.references[0].kind
    }

    /// Glide only: the reference policy's episodes in the real environment, whose return is
    /// achievable (a lower bound on the optimum) while the bound cannot be beaten.
    #[inline]
    pub const fn reference_run(&self) -> Option<&Episodes> {
        self.reference_run.as_ref()
    }

    /// Pairs `episodes` with the references episode by episode.
    pub fn compare(&self, episodes: &Episodes) -> Comparison {
        let (policy_return, return_error) = mean_and_error(&episodes.discounted_returns);
        let optimal_return = mean_optimal_return(&self.references);
        let ratios: Vec<f32> = episodes
            .discounted_returns
            .iter()
            .zip(&self.references)
            .filter(|(_, reference)| reference.delivery > 0.0 && reference.optimal_return > 0.0)
            .map(|(policy, reference)| policy / reference.optimal_return)
            .collect();
        let (ratio, ratio_error) = mean_and_error(&ratios);
        Comparison {
            evaluation: episodes.summary(),
            kind: self.kind(),
            policy_return,
            return_error,
            optimal_return,
            regret: optimal_return - policy_return,
            ratio,
            ratio_error,
            optimal_delivery: solvable_fraction(&self.references),
            optimal_steps: mean_optimal_steps(&self.references),
            reference_return: self
                .reference_run
                .as_ref()
                .map(|run| mean_and_error(&run.discounted_returns).0),
        }
    }
}

impl fmt::Display for Target {
    /// The optimum and, for glide, the reference policy's measured return beside it.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "optimum {:.3} ({}) | delivery {:.3} | steps {:.1}",
            mean_optimal_return(&self.references),
            self.kind(),
            solvable_fraction(&self.references),
            mean_optimal_steps(&self.references),
        )?;
        let Some(episodes) = &self.reference_run else {
            return Ok(());
        };
        let (reached, error) = mean_and_error(&episodes.discounted_returns);
        let evaluation = episodes.summary();
        write!(
            formatter,
            "\nreference policy {reached:.3} +- {error:.3} (reference) | delivery {:.3} | steps {:.1}",
            evaluation.delivery_rate, evaluation.mean_steps
        )?;
        Ok(())
    }
}

/// A policy measured against the optimum on the same held-out episodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comparison {
    /// The policy's undiscounted means, as [`evaluate`] reports them.
    pub evaluation: Evaluation,
    /// Which kind of optimum `optimal_return` is.
    pub kind: Kind,
    /// Mean discounted return of the policy and its standard error over episodes (a normal
    /// interval is the mean plus or minus 1.96 of it; no bootstrap).
    pub policy_return: f32,
    pub return_error: f32,
    pub optimal_return: f32,
    /// `optimal_return - policy_return`: what the policy leaves on the table per episode.
    pub regret: f32,
    /// Mean over solvable episodes of policy return over optimal return, and its standard error:
    /// 1.0 is optimal. Against a bound it cannot exceed 1.
    pub ratio: f32,
    pub ratio_error: f32,
    /// Share of episodes the optimum delivers.
    pub optimal_delivery: f32,
    pub optimal_steps: f32,
    /// Glide only: the mean discounted return of the reference policy, which is achievable (the
    /// bound is not), so the best known score lies between the two.
    pub reference_return: Option<f32>,
}

impl fmt::Display for Comparison {
    /// `policy X +- se | optimum Y (kind) | ratio R +- se | delivery D vs Ds`, plus the
    /// reference policy's return for glide worlds.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "policy {:.3} +- {:.3} | optimum {:.3} ({}) | ratio {:.3} +- {:.3} | delivery {:.3} vs {:.3}",
            self.policy_return,
            self.return_error,
            self.optimal_return,
            self.kind,
            self.ratio,
            self.ratio_error,
            self.evaluation.delivery_rate,
            self.optimal_delivery,
        )?;
        match self.reference_return {
            Some(reference) => write!(formatter, " | reference {reference:.3}"),
            None => Ok(()),
        }
    }
}

/// [`run_held_out`] and [`Target::compare`]: the policy against the optimum on the same episodes.
pub fn evaluate_against(
    world: &World,
    target: &Target,
    policy: impl FnMut(&Tensor) -> Result<Tensor, ExampleError>,
) -> Result<Comparison, ExampleError> {
    Ok(target.compare(&run_held_out(world, policy)?))
}

/// Mean and standard error of the mean (sample deviation over the square root of the count; 0
/// for fewer than two values).
pub fn mean_and_error(values: &[f32]) -> (f32, f32) {
    let count = values.len() as f32;
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f32>() / count;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let spread = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / (count - 1.0);
    (mean, (spread / count).sqrt())
}

/// Uniform random actions for `lanes` lanes: an index per lane when discrete, else a command
/// in `[-1, 1]` per axis.
pub fn random_actions(
    config: Config,
    stream: &mut Stream,
    lanes: usize,
) -> Result<Tensor, TensorError> {
    match config.actions {
        ActionMode::Discrete => stream.integers(
            &[lanes, 1],
            IntegerRange::new(0, config.action_count() as i64),
        ),
        ActionMode::Continuous => stream
            .uniform(&[lanes, config.grid.dimensions()])?
            .mul_scalar(2.0f32)?
            .sub_scalar(1.0f32),
    }
}
