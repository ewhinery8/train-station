//! A delivery robot must pick up a load and bring it to the depot across open ground, mud and
//! walls. Nobody can say which move is right in each cell, but the world pays a reward when the
//! load arrives. This program learns the moves from that reward alone with a deep Q network
//! (Mnih et al., 2015, <https://www.nature.com/articles/nature14236>) in its stable modern
//! form: a Double DQN target (van Hasselt et al., 2016), a Huber loss, a replay buffer, a slowly
//! averaged target network and a decaying epsilon. It ends by checking, on held-out episodes,
//! that the policy really learned. `--preset tiny|small|volume` picks the world (default tiny).
//! Run with `cargo run --release -p train-station-examples --bin dqn`.
//! Guide: `docs/tutorials/reinforcement_learning/dqn.md`.
use std::time::Instant;

use train_station::{IntegerRange, ReduceOptions, Tensor, no_grad};
use train_station_examples::data::Stream;
use train_station_examples::layers::{Activation, feedforward::Feedforward};
use train_station_examples::losses::huber_loss;
use train_station_examples::optimizers::{AdamW, clip_global_norm};
use train_station_examples::rl::config::{ActionMode, Config, Preset, WORLD_SEED};
use train_station_examples::rl::critic::{bellman_target, double_dqn_value};
use train_station_examples::rl::evaluation::{EpisodeLog, RANDOM_POLICY_SEED, Target};
use train_station_examples::rl::network::{adam_settings, mlp};
use train_station_examples::rl::options::{Accepted, parse_options};
use train_station_examples::rl::proof::{
    CURVE_HEADER, curve_row, ensure_near_optimum, host_line, record_comparison,
};
use train_station_examples::rl::replay::{ActionKind, ReplayBuffer, Transitions, collect};
use train_station_examples::rl::{Environment, World, evaluate_against, random_actions};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::{ExampleError, Report, say};

/// The one run seed. Every random stream is `SEED * 8 + role`.
const SEED: u64 = 1;
const ROLE_NETWORK: u64 = 0;
const ROLE_EXPLORATION: u64 = 3;
const ROLE_SAMPLING: u64 = 4;
const ROLE_ENVIRONMENT: u64 = 5;

// The budget counts iterations and samples. It follows from the world's size and the
// algorithm, not from wall-clock time or this machine's core count.
const ITERATIONS: usize = 30_000;
const LOG_POINTS: usize = 10;
const LANES: usize = 32;
const COLLECT_STEPS: usize = 4;
const UPDATES_PER_ITERATION: usize = 4;
const BATCH: usize = 128;
const REPLAY_CAPACITY: usize = 100_000;
const WARMUP_ROWS: usize = 2_048;
const HIDDEN: usize = 128;
const LEARNING_RATE: f32 = 3e-4;
/// Each update moves the target this fraction of the way to the online network.
const TARGET_TAU: f32 = 0.005;
const MAX_GRADIENT_NORM: f32 = 10.0;
const EPSILON_END: f32 = 0.05;
/// Epsilon falls linearly over this fraction of the iterations, then stays at `EPSILON_END`.
const DECAY_FRACTION: f32 = 0.2;

/// The run passes if the trained policy reaches this share of the exact optimum's return on
/// the held-out episodes (and beats the random and untrained policies by the standard margin).
/// Three seeds reached 0.955 to 0.971; the scripted controller reaches 0.86.
const FLOOR: f32 = 0.85;

/// The best action under the online network: `[batch, 1]` I64, the first one wins a tie.
fn greedy(
    network: &Feedforward,
    online: &Parameters,
    observation: &Tensor,
) -> Result<Tensor, ExampleError> {
    Ok(network
        .forward(online, observation)?
        .argmax(Some(1), true)?)
}

/// Each lane takes a uniformly random action with probability `epsilon`, else the greedy one.
fn epsilon_greedy(
    (network, online): (&Feedforward, &Parameters),
    (observation, epsilon): (&Tensor, f32),
    noise: &mut Stream,
) -> Result<Tensor, ExampleError> {
    let _guard = no_grad();
    let lanes = observation.shape()[0];
    let scores = network.forward(online, observation)?;

    let explore = noise.uniform(&[lanes, 1])?.lt(&Tensor::scalar(epsilon)?)?;
    let commands = IntegerRange::new(0, scores.shape()[1] as i64);
    let random = noise.integers(&[lanes, 1], commands)?;
    Ok(random.where_cond(&explore, &scores.argmax(Some(1), true)?)?)
}

/// The Huber loss of the value of the action each row took against its Double DQN target, the
/// mean best online value (it should grow with the real returns and not run away) and the mean
/// target. `gather` picks the taken action's output, so only that output of each row receives
/// gradient.
fn dqn_loss(
    (network, online, target): (&Feedforward, &Parameters, &Parameters),
    batch: &Transitions,
    discount: f32,
) -> Result<(Tensor, Tensor, Tensor), ExampleError> {
    let scores = network.forward(online, &batch.observations)?;
    let taken = scores.gather(1, &batch.actions)?;
    let best = scores
        .detach()
        .max_dims(&ReduceOptions::new([1isize], true))?;

    // The target is a constant: the online network picks the next action, the frozen one values it.
    let goal = {
        let _guard = no_grad();
        let online_next = network.forward(online, &batch.final_observations)?;
        let target_next = network.forward(target, &batch.final_observations)?;
        let next_value = double_dqn_value(&online_next, &target_next)?;
        bellman_target((&batch.rewards, &batch.terminated), &next_value, discount)?
    };

    Ok((huber_loss(&taken, &goal, 1.0)?, best.mean()?, goal.mean()?))
}

fn main() -> Result<(), ExampleError> {
    let started = Instant::now();
    let (arguments, options) =
        parse_options(env!("CARGO_BIN_NAME"), Preset::Tiny, Accepted::default())?;
    let mut report = Report::new();
    let stream = |role: u64| SEED * 8 + role;

    // step 1: the task. DQN picks one of a few commands, so the actions are discrete. The
    // optimum is the best any policy can score on the same held-out episodes.
    let config = Config {
        actions: ActionMode::Discrete,
        ..options.preset.config()
    };
    let world = World::generate(config, WORLD_SEED)?;
    let target_score = Target::new(&world)?;
    let (features, commands) = (config.observation_size(), config.action_count());
    say!(report, "step 1: the task, preset {}", options.preset);
    say!(
        report,
        "{features} observation features, {commands} commands"
    );
    say!(report, "{target_score}");

    let mut dice = Stream::new(RANDOM_POLICY_SEED);
    let random = evaluate_against(&world, &target_score, |observation| {
        Ok(random_actions(config, &mut dice, observation.shape()[0])?)
    })?;

    // step 2: one network scores every command in a state. The target is a frozen copy of it.
    let mut builder = Builder::new(Initializer::random(stream(ROLE_NETWORK)));
    let widths = [features, HIDDEN, HIDDEN, commands];
    let gains = (2.0f32.sqrt(), 1.0);
    let network = mlp(&mut builder, "q", (&widths, Activation::Relu, gains))?;
    let mut online = builder.finish();
    let mut target = online.frozen_copy()?;
    let mut optimizer = AdamW::new(adam_settings(LEARNING_RATE, 1e-8), online.parameters())?;

    let untrained = evaluate_against(&world, &target_score, |observation| {
        greedy(&network, &online, observation)
    })?;
    say!(
        report,
        "step 2: Q network {widths:?}, {} parameters",
        online.parameter_elements()
    );

    // step 3: fill the replay with random experience (epsilon 1), one chunk per iteration.
    let mut environment = Environment::new(&world, LANES, stream(ROLE_ENVIRONMENT))?;
    let mut log = EpisodeLog::new(LANES)?;
    let mut replay = ReplayBuffer::new(REPLAY_CAPACITY, features, ActionKind::Index)?;
    let mut exploration = Stream::new(stream(ROLE_EXPLORATION));
    let mut sampling = Stream::new(stream(ROLE_SAMPLING));

    while replay.len() < WARMUP_ROWS {
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            epsilon_greedy((&network, &online), (observation, 1.0), &mut exploration)
        })?;
        replay.push(&chunk)?;
    }
    say!(report, "step 3: {} transitions in the replay", replay.len());

    // step 4: the Double DQN target and the loss on one sampled batch.
    let batch = replay.sample(&mut sampling, BATCH)?;
    let (loss, max_q, goal) = dqn_loss((&network, &online, &target), &batch, config.discount)?;
    say!(
        report,
        "step 4: y = r + gamma (1 - terminated) Q_target(s', argmax Q_online(s'))"
    );
    say!(
        report,
        "Huber loss {:.5}, mean max Q {:.4}, mean target {:.4}",
        loss.item::<f32>()?,
        max_q.item::<f32>()?,
        goal.item::<f32>()?
    );

    // step 5: collect, update, nudge the target, and compare with the optimum at each log point.
    say!(
        report,
        "step 5: training, {ITERATIONS} iterations\n{CURVE_HEADER}"
    );
    let decay_iterations = DECAY_FRACTION * ITERATIONS as f32;
    let every = ITERATIONS / LOG_POINTS;
    let mut health = Tensor::zeros(&[2])?;

    for iteration in 1..=ITERATIONS {
        let epsilon = 1.0 + (EPSILON_END - 1.0) * (iteration as f32 / decay_iterations).min(1.0);
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            epsilon_greedy(
                (&network, &online),
                (observation, epsilon),
                &mut exploration,
            )
        })?;
        replay.push(&chunk)?;

        for _ in 0..UPDATES_PER_ITERATION {
            let batch = replay.sample(&mut sampling, BATCH)?;
            let (loss, max_q, _) = dqn_loss((&network, &online, &target), &batch, config.discount)?;
            loss.backward()?;

            let mut gradients = online.gradients();
            clip_global_norm(&mut gradients, MAX_GRADIENT_NORM)?;
            optimizer.step(online.parameters_mut(), &gradients)?;
            online.zero_gradients()?;
            target.soft_update_from(&online, TARGET_TAU)?;

            health = health.add(&Tensor::stack(&[&loss.detach(), &max_q], 0)?)?;
            health.eval()?;
            for parameter in online.parameters() {
                parameter.eval()?;
            }
        }

        if iteration % every == 0 {
            let [loss, max_q] = health
                .div_scalar((every * UPDATES_PER_ITERATION) as f32)?
                .to_vec::<f32>()?[..]
            else {
                unreachable!("two health statistics");
            };
            health = Tensor::zeros(&[2])?;
            let held_out = evaluate_against(&world, &target_score, |observation| {
                greedy(&network, &online, observation)
            })?;

            let row = curve_row(iteration as u64, &held_out);
            say!(
                report,
                "{row} | epsilon {epsilon:.2} loss {loss:.4} max Q {max_q:.3}"
            );
            record_comparison(&mut report, (iteration as u64, &held_out))?;
        }
    }

    // step 6: the same held-out episodes for every policy, and the check that it learned.
    let trained = evaluate_against(&world, &target_score, |observation| {
        greedy(&network, &online, observation)
    })?;
    say!(report, "step 6: held-out comparison with the optimum");
    for (name, result) in [
        ("random", &random),
        ("untrained", &untrained),
        ("trained", &trained),
    ] {
        say!(report, "{name:9} {result}");
    }
    ensure_near_optimum(&trained, [&random, &untrained], FLOOR)?;

    say!(
        report,
        "learned: {:.3} of the optimal return",
        trained.ratio
    );
    say!(report, "{}", host_line(started));
    report.finish(&arguments.output)
}
