//! A delivery drone must pick up a load and bring it to the depot across open ground, wind and
//! walls, steering with a continuous thrust on each axis through a noisy sensor. This program
//! learns the thrusts from the delivery reward alone with Soft Actor-Critic (Haarnoja et al.,
//! 2018, <https://arxiv.org/abs/1812.05905>): a policy that keeps as random as the task allows,
//! two critics that score its commands, and a temperature that is learned, not tuned, to hold
//! that randomness at a target. `--preset small|volume|tiny` picks the world (default small).
//! The run ends by checking the trained policy against the environment's optimum on held-out
//! episodes. Run with `cargo run --release -p train-station-examples --bin sac`.
//! Guide: `docs/tutorials/reinforcement_learning/sac.md`.
use std::time::Instant;

use train_station::Tensor;
use train_station_examples::data::Stream;
use train_station_examples::optimizers::AdamW;
use train_station_examples::rl::config::{ActionMode, Config, Preset, WORLD_SEED};
use train_station_examples::rl::critic::{TwinCritic, adam};
use train_station_examples::rl::evaluation::{EpisodeLog, RANDOM_POLICY_SEED, Target};
use train_station_examples::rl::options::{Accepted, parse_options};
use train_station_examples::rl::proof::{
    CURVE_HEADER, curve_row, ensure_near_optimum, host_line, record_comparison,
};
use train_station_examples::rl::replay::{ActionKind, ReplayBuffer, collect};
use train_station_examples::rl::soft::{SoftActor, Temperature, actor_update, soft_target};
use train_station_examples::rl::{Environment, World, evaluate_against, random_actions};
use train_station_examples::{ExampleError, Point, Report, ensure, say};

/// The one run seed. Every random stream is `SEED * 8 + role`.
const SEED: u64 = 1;
const ROLE_ACTOR: u64 = 0;
const ROLE_CRITICS: u64 = 1; // and 2
const ROLE_EXPLORATION: u64 = 3;
const ROLE_SAMPLING: u64 = 4;
const ROLE_ENVIRONMENT: u64 = 5;
const ROLE_TARGET_NOISE: u64 = 6;
const ROLE_ACTOR_NOISE: u64 = 7;

// The budget counts environment steps and updates, never wall-clock time or this machine's
// core count, and it is not fitted to this host: 32 lanes make 128 rows per iteration, every row
// gets one update, and 600 iterations are 76,800 steps, past where the held-out return levels off.
const ITERATIONS: usize = 600;
const LOG_POINTS: usize = 10;
const LANES: usize = 32;
const COLLECT_STEPS: usize = 4;
const UPDATES_PER_ITERATION: usize = LANES * COLLECT_STEPS;
const BATCH: usize = 256;
const REPLAY_CAPACITY: usize = 100_000;
/// Rows of uniformly random thrusts collected before the first update.
const WARMUP_ROWS: usize = 5_000;
const HIDDEN: usize = 256;
const LEARNING_RATE: f32 = 3e-4;
/// Each update moves a target critic this fraction of the way to its online critic.
const TAU: f32 = 0.005;
const INITIAL_ALPHA: f32 = 0.2;

/// The run passes if the trained policy reaches this share of the optimum's return and beats the
/// random and untrained policies by the margin of `ensure_near_optimum`. The optimum on this
/// preset is a bound that no policy reaches: the reference path controller gets 0.86 of it. Three
/// seeds reached 0.859 to 0.864 of the bound (0.997 to 1.004 of the reference), so this floor,
/// 0.75 of the bound or 0.87 of the reference, sits well below what a learning run reaches.
const FLOOR: f32 = 0.75;

fn main() -> Result<(), ExampleError> {
    let started = Instant::now();
    let (arguments, options) =
        parse_options(env!("CARGO_BIN_NAME"), Preset::Small, Accepted::default())?;
    let mut report = Report::new();
    let stream = |role: u64| SEED * 8 + role;

    // step 1: the task. SAC outputs one real number per axis, so the actions are continuous.
    let config = Config {
        actions: ActionMode::Continuous,
        ..options.preset.config()
    };
    let world = World::generate(config, WORLD_SEED)?;
    let (features, axes) = (config.observation_size(), config.action_width());
    say!(report, "step 1: the task, preset {}", options.preset);
    say!(
        report,
        "{features} observation features, {axes} thrust axes"
    );

    let target = Target::new(&world)?;
    say!(report, "{target}");
    let mut dice = Stream::new(RANDOM_POLICY_SEED);
    let random = evaluate_against(&world, &target, |observation| {
        Ok(random_actions(config, &mut dice, observation.shape()[0])?)
    })?;
    say!(report, "random policy:  {random}");

    // step 2: a policy that outputs a Gaussian per axis (squashed by tanh into the thrust
    // range), two critics with slow target copies, and the temperature alpha = exp(log_alpha).
    let mut actor = SoftActor::new(stream(ROLE_ACTOR), (features, HIDDEN, axes))?;
    let mut critic = TwinCritic::new(
        features + axes,
        HIDDEN,
        [stream(ROLE_CRITICS), stream(ROLE_CRITICS + 1)],
    )?;
    let mut temperature = Temperature::new((INITIAL_ALPHA, axes), LEARNING_RATE)?;
    let settings = adam(LEARNING_RATE);
    let mut actor_optimizer = AdamW::new(settings, actor.store.parameters())?;
    let mut critic_optimizers = critic.optimizers(settings)?;

    let mode = |actor: &SoftActor| {
        let policy = |observation: &Tensor| Ok(actor.mode(observation)?);
        evaluate_against(&world, &target, policy)
    };
    let untrained = mode(&actor)?;
    say!(
        report,
        "step 2: actor [{features}, {HIDDEN}, {HIDDEN}, {}]",
        2 * axes
    );
    say!(
        report,
        "{} actor parameters, two critics of {} parameters each",
        actor.store.parameter_elements(),
        critic.online[0].parameter_elements()
    );
    say!(
        report,
        "alpha {INITIAL_ALPHA}, target entropy {}",
        temperature.target_entropy()
    );
    say!(report, "untrained actor: {untrained}");

    // step 3: fill the replay with random thrusts, one chunk per iteration. Then the actor takes
    // over and acts with draws from its own distribution, which is where its exploration comes from.
    let mut environment = Environment::new(&world, LANES, stream(ROLE_ENVIRONMENT))?;
    let mut log = EpisodeLog::new(LANES)?;
    let mut replay = ReplayBuffer::new(REPLAY_CAPACITY, features, ActionKind::Vector(axes))?;
    let mut exploration = Stream::new(stream(ROLE_EXPLORATION));
    let mut sampling = Stream::new(stream(ROLE_SAMPLING));
    let mut target_noise = Stream::new(stream(ROLE_TARGET_NOISE));
    let mut actor_noise = Stream::new(stream(ROLE_ACTOR_NOISE));

    while replay.len() < WARMUP_ROWS {
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            Ok(random_actions(
                config,
                &mut exploration,
                observation.shape()[0],
            )?)
        })?;
        replay.push(&chunk)?;
    }
    say!(report, "step 3: {} random rows in the replay", replay.len());

    // step 4: the soft Bellman target. The next thrust is a draw from the current policy, and the
    // critics' value of it is lowered by alpha times its log probability, a bonus for randomness.
    // The minimum of the two target critics counters over-estimation. A delivery bootstraps nothing.
    let batch = replay.sample(&mut sampling, BATCH)?;
    let alpha = temperature.alpha()?;
    let draw = |stream: &mut Stream| stream.normal(&[BATCH, axes], 1.0);
    let goal = soft_target(
        (&actor, &critic),
        (&batch, &draw(&mut target_noise)?, &alpha),
        config.discount,
    )?;
    let pair = (&batch.observations, &batch.actions);
    let mean = |tensor: &Tensor| tensor.mean()?.item::<f32>();
    let loss = mean(&critic.loss(pair, &goal)?)?;
    say!(
        report,
        "step 4: y = r + gamma (1 - terminated) (min Q'(s', a') - alpha log pi(a'|s'))"
    );
    say!(
        report,
        "mean Q1 {:.4}, y {:.4}, critic loss {loss:.5}",
        mean(&critic.values(pair)?[0])?,
        mean(&goal)?
    );

    // step 5: the actor climbs `min Q - alpha log pi` through the frozen critics by the
    // reparameterization trick, and alpha moves toward whatever holds the entropy at its target.
    let update = actor_update(
        (&actor, &critic),
        (&batch.observations, &draw(&mut actor_noise)?, &alpha),
    )?;
    let reached = update.gradients.iter().all(Option::is_some);
    ensure(reached, "the actor loss reaches every actor parameter")?;
    say!(report, "step 5: actor loss {:.4}", mean(&update.loss)?);
    say!(
        report,
        "{} actor tensors get gradients, no critic; entropy {:.3} against target {}",
        update.gradients.len(),
        -mean(&update.log_prob)?,
        temperature.target_entropy()
    );

    // step 6: collect, then one update per collected row: critics, actor, temperature, targets.
    say!(report, "step 6: training, {ITERATIONS} iterations");
    say!(report, "{CURVE_HEADER}");
    let mut health = Tensor::zeros(&[2])?;
    for iteration in 1..=ITERATIONS {
        let chunk = collect((&mut environment, &mut log), COLLECT_STEPS, |observation| {
            Ok(actor.act(observation, &mut exploration)?)
        })?;
        replay.push(&chunk)?;

        for _ in 0..UPDATES_PER_ITERATION {
            let batch = replay.sample(&mut sampling, BATCH)?;
            let alpha = temperature.alpha()?;
            let goal = soft_target(
                (&actor, &critic),
                (&batch, &draw(&mut target_noise)?, &alpha),
                config.discount,
            )?;
            let loss = critic.loss((&batch.observations, &batch.actions), &goal)?;
            loss.backward()?;
            critic.step(&mut critic_optimizers)?;

            let update = actor_update(
                (&actor, &critic),
                (&batch.observations, &draw(&mut actor_noise)?, &alpha),
            )?;
            actor.step(&mut actor_optimizer, &update.gradients)?;
            temperature.step(&update.log_prob)?;
            critic.soft_update(TAU)?;

            let entropy = update.log_prob.mean()?.neg()?;
            health = health.add(&Tensor::stack(&[&loss.detach(), &entropy], 0)?)?;
            health.eval()?;
        }

        if iteration % (ITERATIONS / LOG_POINTS) == 0 {
            let updates = ((ITERATIONS / LOG_POINTS) * UPDATES_PER_ITERATION) as f32;
            let [loss, entropy] = health.div_scalar(updates)?.to_vec::<f32>()?[..] else {
                unreachable!("two health statistics");
            };
            health = Tensor::zeros(&[2])?;
            let probe = replay.sample(&mut sampling, BATCH)?;
            let mean_q = mean(&critic.values((&probe.observations, &probe.actions))?[0])?;
            let alpha = mean(&temperature.alpha()?)?;
            let held_out = mode(&actor)?;

            let step = (iteration * UPDATES_PER_ITERATION) as u64;
            say!(report, "{}", curve_row(step, &held_out));
            say!(
                report,
                "         critic loss {loss:.4}, mean Q {mean_q:.3}, alpha {alpha:.4}, entropy {entropy:.3}, training delivery {:.3}",
                log.drain()?.delivery_rate
            );
            record_comparison(&mut report, (step, &held_out))?;
            for (series, value) in [
                ("critic_loss", loss),
                ("mean_q", mean_q),
                ("alpha", alpha),
                ("entropy", entropy),
            ] {
                report.metric(series, Point { step, value })?;
            }
        }
    }

    // step 7: the same held-out episodes for every policy, and the check against the optimum.
    let trained = mode(&actor)?;
    say!(report, "step 7: held-out evaluation");
    say!(report, "random    {random}");
    say!(report, "untrained {untrained}");
    say!(report, "trained   {trained}");
    ensure_near_optimum(&trained, [&random, &untrained], FLOOR)?;
    say!(report, "learned: ratio {:.3} of the optimum", trained.ratio);
    say!(report, "{}", host_line(started));
    say!(report, "artifacts: summary.txt, metrics.csv");
    report.finish(&arguments.output)
}
