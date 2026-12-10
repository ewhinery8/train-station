//! You want a delivery agent that learns from its own recent experience and needs no replay
//! memory. Proximal policy optimization (Schulman et al., 2017) collects a rollout from many
//! lanes at once, scores every action with generalized advantage estimation (GAE, Schulman
//! et al., 2016) and improves the policy with several clipped passes over the rollout before
//! throwing it away. `--actions discrete|continuous` picks a categorical or a Gaussian policy;
//! `--lambda` sets GAE's smoothing, `--preset` and `--output` work as in the other programs. The
//! run ends in a check that the trained policy reaches a share of the optimum. Guide:
//! `docs/tutorials/reinforcement_learning/ppo.md`.
use std::time::Instant;

use train_station::Tensor;
use train_station_examples::data::{Sampler, Stream, rows};
use train_station_examples::layers::Activation;
use train_station_examples::layers::feedforward::Feedforward;
use train_station_examples::optimizers::AdamW;
use train_station_examples::rl::evaluation::{RANDOM_POLICY_SEED, Target, evaluate_against};
use train_station_examples::rl::network::{adam_settings, mlp, set_learning_rates, step_networks};
use train_station_examples::rl::options::{Accepted, parse_arguments};
use train_station_examples::rl::proof::{CURVE_HEADER, ensure_near_optimum, host_line};
use train_station_examples::rl::rollout::{Advantages, Health, Rollout, collect_rollout};
use train_station_examples::rl::rollout::{explained_variance, minibatch_health, take_smoothing};
use train_station_examples::rl::rollout::{generalized_advantage, normalize_advantages};
use train_station_examples::rl::{ActionMode, Config, Environment, EpisodeLog, Preset, World};
use train_station_examples::rl::{WORLD_SEED, heads, random_actions};
use train_station_examples::store::{Builder, Initializer, Param, Parameters};
use train_station_examples::{ExampleError, Report, say};

/// The run seed; every stream below is `SEED * 8 + role`.
const SEED: u64 = 1;
const HIDDEN: usize = 128;
/// Counts come from the algorithm and the task's scale, never from this machine's cores or
/// speed: 128 lanes of 128 steps make 16384 samples, trained in 8 minibatches per epoch.
const LANES: usize = 128;
const STEPS: usize = 128;
const EPOCHS: usize = 8;
const MINIBATCH: usize = 2048;
const LEARNING_RATE: f32 = 3e-4;
const CLIP: f32 = 0.2;
const VALUE_WEIGHT: f32 = 0.5;
const MAX_GRADIENT_NORM: f32 = 0.5;
/// A safety stop: the epochs of an update end early once the policy has drifted this far.
const TARGET_KL: f32 = 0.02;
const LOG_STD_RANGE: (f32, f32) = (-2.0, 0.5);

/// An actor, a critic and one optimizer each. The actor's output is the logits of the discrete
/// commands, or the mean of the continuous command, whose log standard deviation is one
/// trainable number per axis.
struct Agent {
    actor: Feedforward,
    actor_store: Parameters,
    log_std: Option<Param>,
    critic: Feedforward,
    critic_store: Parameters,
    optimizers: [AdamW; 2],
    /// A categorical policy keeps exploring while its entropy is rewarded.
    entropy_weight: f32,
}

impl Agent {
    fn new(config: &Config) -> Result<Self, ExampleError> {
        let (width, actions) = (config.observation_size(), config.actions);
        let outputs = match actions {
            ActionMode::Discrete => config.action_count(),
            ActionMode::Continuous => config.action_width(),
        };

        // Hidden gain sqrt(2), policy head 0.01, value head 1 (small first moves, then learning).
        let mut builder = Builder::new(Initializer::random(SEED * 8));
        let widths = [width, HIDDEN, HIDDEN, outputs];
        let gains = (std::f32::consts::SQRT_2, 0.01);
        let actor = mlp(&mut builder, "actor", (&widths, Activation::Tanh, gains))?;
        let log_std = match actions {
            ActionMode::Discrete => None,
            ActionMode::Continuous => Some(builder.constant("actor.log_std", (&[outputs], 0.0))?),
        };
        let actor_store = builder.finish();

        let mut builder = Builder::new(Initializer::random(SEED * 8 + 1));
        let widths = [width, HIDDEN, HIDDEN, 1];
        let gains = (std::f32::consts::SQRT_2, 1.0);
        let critic = mlp(&mut builder, "critic", (&widths, Activation::Tanh, gains))?;
        let critic_store = builder.finish();

        let adam = adam_settings(LEARNING_RATE, 1e-5);
        Ok(Self {
            optimizers: [
                AdamW::new(adam, actor_store.parameters())?,
                AdamW::new(adam, critic_store.parameters())?,
            ],
            entropy_weight: if log_std.is_none() { 0.01 } else { 0.0 },
            actor,
            actor_store,
            log_std,
            critic,
            critic_store,
        })
    }

    fn value(&self, observations: &Tensor) -> Result<Tensor, ExampleError> {
        Ok(self.critic.forward(&self.critic_store, observations)?)
    }

    /// The actor's output and, for a Gaussian policy, its log standard deviation: a plain
    /// parameter, bounded by a clamp that can only stall it.
    fn head(&self, obs: &Tensor) -> Result<(Tensor, Option<Tensor>), ExampleError> {
        let output = self.actor.forward(&self.actor_store, obs)?;
        let (low, high) = LOG_STD_RANGE;
        let log_std = self
            .log_std
            .map(|param| self.actor_store.value(param).clamp(low, high));
        Ok((output, log_std.transpose()?))
    }

    /// Draws `(log_prob, action)`. A continuous sample stays unclamped: the environment clamps
    /// it, and the stored density stays that of the draw.
    fn act(&self, obs: &Tensor, noise: &mut Stream) -> Result<(Tensor, Tensor), ExampleError> {
        let (output, log_std) = self.head(obs)?;
        let Some(log_std) = log_std else {
            let action = heads::sample_categorical(&output, &noise.uniform(output.shape())?)?;
            return Ok((heads::categorical_log_prob(&output, &action)?, action));
        };
        let draw = log_std.exp()?.mul(&noise.normal(output.shape(), 1.0)?)?;
        let action = output.add(&draw)?;
        Ok((
            heads::gaussian_log_prob(&action, &output, &log_std)?,
            action,
        ))
    }

    /// `(log_prob, entropy)` of `actions` under the current policy.
    fn judge(&self, obs: &Tensor, actions: &Tensor) -> Result<(Tensor, Tensor), ExampleError> {
        let (output, log_std) = self.head(obs)?;
        let Some(log_std) = log_std else {
            let entropy = heads::categorical_entropy(&output)?.mean()?;
            return Ok((heads::categorical_log_prob(&output, actions)?, entropy));
        };
        let log_prob = heads::gaussian_log_prob(actions, &output, &log_std)?;
        Ok((log_prob, heads::gaussian_entropy(&log_std)?))
    }

    /// The held-out evaluation's action: the most likely command, or the mean.
    fn greedy(&self, obs: &Tensor) -> Result<Tensor, ExampleError> {
        let (output, log_std) = self.head(obs)?;
        Ok(match log_std {
            None => output.argmax(Some(1), true)?,
            Some(_) => output,
        })
    }
}

fn collect(
    agent: &Agent,
    (environment, log, noise): (&mut Environment, &mut EpisodeLog, &mut Stream),
) -> Result<Rollout, ExampleError> {
    let act = |obs: &Tensor| {
        let (log_prob, action) = agent.act(obs, noise)?;
        Ok((action, log_prob, agent.value(obs)?))
    };
    let value = |finals: &Tensor| agent.value(finals);
    collect_rollout((environment, log), STEPS, (act, value))
}

/// One PPO update: up to `EPOCHS` passes over shuffled minibatches of `rollout`, scored by the
/// GAE `found`, with the health statistics averaged over the passes.
fn update(
    agent: &mut Agent,
    (rollout, found): (&Rollout, &Advantages),
    sampler: &mut Sampler,
) -> Result<Health, ExampleError> {
    let (mut totals, mut passes) = ([0.0f32; 5], 0.0);
    let ev = explained_variance(&rollout.values, &found.returns)?.item::<f32>()?;

    for _ in 0..EPOCHS {
        let (batches, mut epoch) = (sampler.epoch()?, Tensor::zeros(&[5])?);
        let count = batches.len() as f32;
        for chosen in batches {
            let pick = |table: &Tensor| rows(table, &chosen);
            let observations = pick(&rollout.observations)?;

            // The clipped surrogate: no reward for pushing a ratio past 1 +- CLIP.
            let (log_prob, entropy) = agent.judge(&observations, &pick(&rollout.actions)?)?;
            let ratio = log_prob.sub(&pick(&rollout.log_probs)?)?.exp()?;
            let advantage = normalize_advantages(&pick(&found.advantages)?)?;
            let clipped = ratio.clamp(1.0 - CLIP, 1.0 + CLIP)?.mul(&advantage)?;
            let policy_loss = ratio.mul(&advantage)?.minimum(&clipped)?.mean()?.neg()?;
            let value = agent.value(&observations)?;
            let value_loss = value.sub(&pick(&found.returns)?)?.square()?.mean()?;
            let loss = policy_loss
                .add(&value_loss.mul_scalar(VALUE_WEIGHT)?)?
                .sub(&entropy.mul_scalar(agent.entropy_weight)?)?;
            loss.backward()?;

            let stores = [&mut agent.actor_store, &mut agent.critic_store];
            step_networks(stores, &mut agent.optimizers, MAX_GRADIENT_NORM)?;
            let health = minibatch_health([&policy_loss, &value_loss, &entropy], &ratio, CLIP)?;
            epoch = epoch.add(&health)?;
            epoch.eval()?;
        }

        let means = epoch.div_scalar(count)?.to_vec::<f32>()?;
        totals
            .iter_mut()
            .zip(&means)
            .for_each(|(total, mean)| *total += mean);
        passes += 1.0;
        if means[3] > TARGET_KL {
            break;
        }
    }
    Ok(Health::averaged(totals, passes, ev))
}

fn main() -> Result<(), ExampleError> {
    // `--lambda` is local to this program; without --preset the action mode picks the world.
    let (lambda, rest) = take_smoothing(std::env::args().skip(1).collect())?;
    let continuous = rest.iter().any(|argument| argument == "continuous");
    let default = if continuous {
        Preset::Small
    } else {
        Preset::Tiny
    };
    let accepted = Accepted { actions: true };
    let (arguments, options) = parse_arguments(env!("CARGO_BIN_NAME"), (default, accepted), rest)?;
    let (mut report, started) = (Report::new(), Instant::now());

    let mut config = options.preset.config();
    config.actions = options.actions.unwrap_or(config.actions);
    let (actions, discount) = (config.actions, config.discount);
    let world = World::generate(config, WORLD_SEED)?;
    // Update budget and optimality-ratio floor by mode; counts depend on the task, not the host.
    let (updates, floor) = match actions {
        ActionMode::Discrete => (150, 0.9),
        ActionMode::Continuous => (300, 0.8),
    };

    say!(
        report,
        "step 1: the task, {actions:?} actions on {}",
        options.preset
    );
    let target = Target::new(&world)?;
    say!(report, "{target}");
    let mut dice = Stream::new(RANDOM_POLICY_SEED);
    let random = evaluate_against(&world, &target, |obs| {
        Ok(random_actions(config, &mut dice, obs.shape()[0])?)
    })?;

    say!(report, "step 2: an actor and a critic");
    let mut agent = Agent::new(&config)?;
    let untrained = evaluate_against(&world, &target, |obs| agent.greedy(obs))?;

    say!(report, "step 3: collect {STEPS} steps from {LANES} lanes");
    let mut environment = Environment::new(&world, LANES, SEED * 8 + 5)?;
    let (mut log, mut noise) = (EpisodeLog::new(LANES)?, Stream::new(SEED * 8 + 3));
    let mut sampler = Sampler::new(SEED * 8 + 4, STEPS * LANES, MINIBATCH);
    let rollout = collect(&agent, (&mut environment, &mut log, &mut noise))?;
    say!(report, "observations {:?}", rollout.observations.shape());

    say!(report, "step 4: GAE, lambda {lambda}");
    let found = generalized_advantage(&rollout, discount, lambda)?;
    let (low, high) = found.range()?;
    say!(report, "gamma {discount}, advantages {low:.3} to {high:.3}");

    say!(report, "step 5: the first clipped update");
    say!(
        report,
        "{}",
        update(&mut agent, (&rollout, &found), &mut sampler)?
    );

    say!(report, "step 6: {updates} updates, rate annealed to 0");
    say!(report, "{CURVE_HEADER}");
    for step in 2..=updates {
        let rate = LEARNING_RATE * (1.0 - (step - 1) as f32 / updates as f32);
        set_learning_rates(&mut agent.optimizers, rate)?;
        let rollout = collect(&agent, (&mut environment, &mut log, &mut noise))?;
        let found = generalized_advantage(&rollout, discount, lambda)?;
        let health = update(&mut agent, (&rollout, &found), &mut sampler)?;
        if step % (updates / 10) == 0 {
            let held_out = evaluate_against(&world, &target, |obs| agent.greedy(obs))?;
            health.log(&mut report, (step as u64, &held_out))?;
        }
    }

    say!(report, "step 7: held-out evaluation against the optimum");
    let trained = evaluate_against(&world, &target, |obs| agent.greedy(obs))?;
    say!(
        report,
        "random    {random}\nuntrained {untrained}\ntrained   {trained}"
    );
    say!(report, "{}", host_line(started));
    ensure_near_optimum(&trained, [&random, &untrained], floor)?;
    say!(report, "learned: ratio {:.3} of the optimum", trained.ratio);
    report.finish(&arguments.output)
}
