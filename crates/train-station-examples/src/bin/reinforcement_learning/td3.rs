//! A delivery drone must pick up a load and bring it to the depot across open ground, mud, wind
//! and walls. It steers with a continuous thrust command on each axis, and nobody can say which
//! command is right in each place, but the world pays a reward when the load arrives. This
//! program learns the commands from that reward alone with TD3 (Fujimoto, van Hoof and Meger,
//! 2018, <https://arxiv.org/abs/1802.09477>): an actor that outputs the command, two critics
//! that score it, a replay buffer, and three guards against a critic that over-trusts itself.
//! Every score is also set against the best the world allows (its optimum, see `rl::optimum`).
//! `--preset tiny|small|volume` picks the world (default small). The run ends by checking that
//! the trained actor came near the optimum on held-out episodes. Guide:
//! `docs/tutorials/reinforcement_learning/td3.md`.
use std::time::Instant;
use train_station::{GradientOptions, Tensor, no_grad};
use train_station_examples::data::Stream;
use train_station_examples::layers::{Activation, feedforward::Feedforward};
use train_station_examples::optimizers::AdamW;
use train_station_examples::rl::config::{ActionMode, Config, Preset, WORLD_SEED};
use train_station_examples::rl::critic::smoothed_action;
use train_station_examples::rl::critic::{TwinCritic, actor_network, adam, bellman_target};
use train_station_examples::rl::evaluation::{EVALUATION_LANES, EpisodeLog, RANDOM_POLICY_SEED};
use train_station_examples::rl::options::{Accepted, parse_options};
use train_station_examples::rl::proof::{CURVE_HEADER, curve_row, ensure_near_optimum};
use train_station_examples::rl::proof::{host_line, record_comparison};
use train_station_examples::rl::replay::{ActionKind, ReplayBuffer, Transitions, collect};
use train_station_examples::rl::{Environment, Target, World, evaluate_against, random_actions};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::{ExampleError, Point, Report, ensure, say};

/// The one run seed. Every random stream is `SEED * 8 + role`.
const SEED: u64 = 1;
/// Counts are in iterations and rows, and the lane count is fixed: none depends on wall-clock
/// time or this machine's core count. The settings are those of the TD3 paper and of its
/// reference code (Adam 3e-4, tau 0.005, batch 256, one update per collected row).
const HIDDEN: usize = 256;
const LANES: usize = 16;
const COLLECT_STEPS: usize = 8;
const UPDATES_PER_ITERATION: usize = LANES * COLLECT_STEPS;
const ITERATIONS: usize = 600;
const LOG_EVERY: usize = ITERATIONS / 10;
const BATCH: usize = 256;
const CAPACITY: usize = 200_000;
/// Rows of uniformly random commands collected before the first update.
const WARMUP_ROWS: usize = 5_000;
const LEARNING_RATE: f32 = 3e-4;
/// Weight of the online networks in each Polyak update of a target.
const TAU: f32 = 0.005;
/// The run fails unless the trained policy reaches this share of the optimal return (the
/// bound, on `small`). Three seeds reached 0.853, 0.870 and 0.873.
const FLOOR: f32 = 0.8;
/// Standard deviation of the noise added to the actor's command while collecting.
const EXPLORATION_NOISE: f32 = 0.1;
/// Standard deviation of the target-policy smoothing noise, and the bound it is clipped to.
const TARGET_NOISE: f32 = 0.2;
const NOISE_CLIP: f32 = 0.5;
/// The actor and the targets move once per this many critic updates.
const POLICY_DELAY: u64 = 2;

/// The actor's command: the network output squashed into `[-1, 1]` on every axis.
fn command(
    network: &Feedforward,
    actor: &Parameters,
    observation: &Tensor,
) -> Result<Tensor, ExampleError> {
    Ok(network.forward(actor, observation)?.tanh()?)
}

/// The command used while collecting: the actor's plus Gaussian noise, kept inside the bounds.
fn noisy_command(
    (network, actor): (&Feedforward, &Parameters),
    observation: &Tensor,
    noise: &mut Stream,
) -> Result<Tensor, ExampleError> {
    let _guard = no_grad();
    let thrust = command(network, actor, observation)?;
    let jitter = noise.normal(thrust.shape(), EXPLORATION_NOISE)?;
    Ok(thrust.add(&jitter)?.clamp(-1.0, 1.0)?)
}

/// The critics' goal `y = r + gamma (1 - terminated) min(Q1', Q2')(s', a')`, a constant. The
/// next command `a'` comes from the target actor plus clipped noise.
fn critic_target(
    (network, critic): (&Feedforward, &TwinCritic),
    (target_actor, batch): (&Parameters, &Transitions),
    (smoothing, discount): (&mut Stream, f32),
) -> Result<Tensor, ExampleError> {
    let _guard = no_grad();
    let next = command(network, target_actor, &batch.final_observations)?;
    let noise = smoothing.normal(next.shape(), 1.0)?;
    let smoothed = smoothed_action(&next, &noise, (TARGET_NOISE, NOISE_CLIP))?;
    let next_value = critic.target_minimum((&batch.final_observations, &smoothed))?;
    let reward = (&batch.rewards, &batch.terminated);
    Ok(bellman_target(reward, &next_value, discount)?)
}

/// The actor loss `-mean Q1(s, actor(s))` and its gradients for the actor's parameters only.
/// The critic is read through a frozen view: its values are constants, the loss flows through
/// its layers to the actor, and no critic parameter gets a gradient.
fn actor_gradients(
    (network, actor): (&Feedforward, &Parameters),
    critic: &TwinCritic,
    observations: &Tensor,
) -> Result<(Tensor, Vec<Option<Tensor>>), ExampleError> {
    let frozen = critic.frozen_online();
    let thrust = command(network, actor, observations)?;
    let value = critic.value(&frozen[0], (observations, &thrust))?;
    let loss = value.mean()?.neg()?;

    let inputs: Vec<&Tensor> = actor.parameters().iter().collect();
    let gradients = Tensor::gradients(&[&loss], &inputs, GradientOptions::default())?;

    // Evaluate before the view goes away: the gradients read the critic's values.
    let loss = loss.detach();
    loss.eval()?;
    for gradient in gradients.iter().flatten() {
        gradient.eval()?;
    }
    Ok((loss, gradients))
}

fn main() -> Result<(), ExampleError> {
    let started = Instant::now();
    let (arguments, options) =
        parse_options(env!("CARGO_BIN_NAME"), Preset::Small, Accepted::default())?;
    let mut report = Report::new();
    let stream = |role: u64| SEED * 8 + role;

    // step 1: the task. TD3 outputs one real number per axis, so the actions are continuous.
    let config = Config {
        actions: ActionMode::Continuous,
        ..options.preset.config()
    };
    let world = World::generate(config, WORLD_SEED)?;
    let optimum = Target::new(&world)?;
    let (features, axes) = (config.observation_size(), config.grid.dimensions());
    say!(report, "step 1: the task, preset {}", options.preset);
    say!(
        report,
        "{features} features, {axes} thrust axes, {EVALUATION_LANES} held-out episodes"
    );
    say!(report, "{optimum}");

    let mut dice = Stream::new(RANDOM_POLICY_SEED);
    let random = evaluate_against(&world, &optimum, |observation| {
        Ok(random_actions(config, &mut dice, observation.shape()[0])?)
    })?;
    say!(report, "random policy: {random}");

    // step 2: an actor, two critics, and a slow-moving target copy of each of the three.
    let mut builder = Builder::new(Initializer::random(stream(0)));
    let widths = [features, HIDDEN, HIDDEN, axes];
    let policy = actor_network(&mut builder, "pi", (&widths, Activation::Relu))?;
    let mut actor = builder.finish();
    let mut target_actor = actor.frozen_copy()?;
    let mut critic = TwinCritic::new(features + axes, HIDDEN, [stream(1), stream(2)])?;

    let settings = adam(LEARNING_RATE);
    let mut actor_optimizer = AdamW::new(settings, actor.parameters())?;
    let mut critic_optimizers = critic.optimizers(settings)?;

    let untrained = evaluate_against(&world, &optimum, |obs| command(&policy, &actor, obs))?;
    let (actor_size, critic_size) = (
        actor.parameter_elements(),
        critic.online[0].parameter_elements(),
    );
    say!(report, "step 2: actor {widths:?}, {actor_size} parameters");
    say!(report, "two critics, {critic_size} parameters each");
    say!(report, "untrained actor: {untrained}");

    // step 3: fill the replay with uniformly random commands, one chunk per iteration. Then the
    // actor takes over, with noise added so it keeps trying commands it would not choose.
    let mut environment = Environment::new(&world, LANES, stream(5))?;
    let mut log = EpisodeLog::new(LANES)?;
    let mut replay = ReplayBuffer::new(CAPACITY, features, ActionKind::Vector(axes))?;
    let mut noise = Stream::new(stream(3));
    let mut sampling = Stream::new(stream(4));
    let mut smoothing = Stream::new(stream(6));

    while replay.len() < WARMUP_ROWS {
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            Ok(random_actions(config, &mut noise, observation.shape()[0])?)
        })?;
        replay.push(&chunk)?;
    }
    say!(report, "step 3: {} random rows in the replay", replay.len());
    say!(report, "random collection: {:.3?}", log.drain()?);

    // step 4: the critics' goal and its two guards. Target-policy smoothing: noise on the
    // target actor's command, so the goal cannot hinge on one sharp peak of a critic. Clipped
    // double-Q: the smaller of two critics, which cancels the over-estimation that maximizing
    // over one critic's errors causes.
    let batch = replay.sample(&mut sampling, BATCH)?;
    let discount = config.discount;
    let goal = critic_target(
        (&policy, &critic),
        (&target_actor, &batch),
        (&mut smoothing, discount),
    )?;
    let pair = (&batch.observations, &batch.actions);
    let [first, second] = critic.values(pair)?;
    let mean = |tensor: &Tensor| tensor.mean()?.item::<f32>();
    let (q1, q2, target) = (mean(&first)?, mean(&second)?, mean(&goal)?);
    let loss = mean(&critic.loss(pair, &goal)?)?;
    say!(report, "step 4: y = r + gamma min Q'(s', a')");
    say!(report, "mean Q1 {q1:.4}, Q2 {q2:.4}, y {target:.4}");
    say!(report, "critic loss {loss:.5}");

    // step 5: the actor climbs the critic's value, but only every second critic update (a
    // critic that is still moving gives a poor slope), and the targets then follow by Polyak
    // averaging: target <- tau online + (1 - tau) target.
    let (loss, gradients) = actor_gradients((&policy, &actor), &critic, &batch.observations)?;
    let reached = gradients.iter().all(Option::is_some);
    ensure(reached, "the actor loss reaches every actor parameter")?;
    let (value, tensors) = (mean(&loss)?, gradients.len());
    say!(report, "step 5: actor loss -mean Q1(s, pi(s)) {value:.4}");
    say!(report, "{tensors} actor tensors get gradients, no critic");

    // step 6: collect, update the critics, and every POLICY_DELAY updates the actor and targets.
    say!(report, "step 6: training, {ITERATIONS} iterations");
    say!(report, "{CURVE_HEADER}");
    let mut updates = 0u64;
    let (mut critic_sum, mut actor_sum) = (Tensor::scalar(0.0f32)?, Tensor::scalar(0.0f32)?);

    for iteration in 1..=ITERATIONS {
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            noisy_command((&policy, &actor), observation, &mut noise)
        })?;
        replay.push(&chunk)?;

        for _ in 0..UPDATES_PER_ITERATION {
            let batch = replay.sample(&mut sampling, BATCH)?;
            let targets = (&target_actor, &batch);
            let goal = critic_target((&policy, &critic), targets, (&mut smoothing, discount))?;
            let loss = critic.loss((&batch.observations, &batch.actions), &goal)?;
            loss.backward()?;
            critic.step(&mut critic_optimizers)?;
            critic_sum = critic_sum.add(&loss.detach())?;
            critic_sum.eval()?;
            updates += 1;

            if updates.is_multiple_of(POLICY_DELAY) {
                let (loss, gradients) =
                    actor_gradients((&policy, &actor), &critic, &batch.observations)?;
                actor_optimizer.step(actor.parameters_mut(), &gradients)?;
                for parameter in actor.parameters() {
                    parameter.eval()?;
                }
                target_actor.soft_update_from(&actor, TAU)?;
                critic.soft_update(TAU)?;
                actor_sum = actor_sum.add(&loss)?;
                actor_sum.eval()?;
            }
        }

        if iteration % LOG_EVERY == 0 {
            let count = (LOG_EVERY * UPDATES_PER_ITERATION) as f32;
            let q_loss = critic_sum.item::<f32>()? / count;
            let pi_loss = actor_sum.item::<f32>()? / (count / POLICY_DELAY as f32);
            (critic_sum, actor_sum) = (Tensor::scalar(0.0f32)?, Tensor::scalar(0.0f32)?);
            let step = updates;
            let held_out = evaluate_against(&world, &optimum, |obs| command(&policy, &actor, obs))?;
            let probe = replay.sample(&mut sampling, BATCH)?;
            let mean_q = mean(&critic.values((&probe.observations, &probe.actions))?[0])?;

            say!(report, "{}", curve_row(step, &held_out));
            say!(
                report,
                "         critic loss {q_loss:.4}, mean Q {mean_q:.3}, actor loss {pi_loss:.3}"
            );
            record_comparison(&mut report, (step, &held_out))?;
            for (series, value) in [
                ("critic_loss", q_loss),
                ("mean_q", mean_q),
                ("actor_loss", pi_loss),
            ] {
                report.metric(series, Point { step, value })?;
            }
        }
    }

    // step 7: the same held-out episodes for every policy, each against the optimum.
    let trained = evaluate_against(&world, &optimum, |obs| command(&policy, &actor, obs))?;
    say!(report, "step 7: held-out evaluation against the optimum");
    say!(report, "random    {random}");
    say!(report, "untrained {untrained}");
    say!(report, "trained   {trained}");
    ensure_near_optimum(&trained, [&random, &untrained], FLOOR)?;
    say!(report, "learned: ratio {:.3} of the optimum", trained.ratio);
    say!(report, "{}", host_line(started));
    say!(report, "artifacts: summary.txt, metrics.csv");
    report.finish(&arguments.output)
}
