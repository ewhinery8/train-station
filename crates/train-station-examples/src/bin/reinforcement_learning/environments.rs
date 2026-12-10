//! The world every reinforcement-learning tutorial plays in: open ground, rough mud and walls
//! with smooth wind, where an agent finds a pickup point and delivers it to the depot. Draws the
//! map, drives it with a scripted controller, compares sparse and dense rewards, shows episode
//! ends and auto-reset, checks determinism and prints the random and scripted baselines next to
//! the best possible score (an exact optimum, or a certified bound with a reference policy).
//! Run `--preset tiny|small|volume`; guide: `docs/tutorials/reinforcement_learning/environments.md`.
use train_station::{Bool, Tensor};
use train_station_examples::data::{Stream, bits};
use train_station_examples::rl::config::{ActionMode, Config, Preset, RewardMode, WORLD_SEED};
use train_station_examples::rl::evaluation::{EpisodeLog, RANDOM_POLICY_SEED};
use train_station_examples::rl::options::{Accepted, parse_options};
use train_station_examples::rl::render::{Mark, render_map};
use train_station_examples::rl::world::command_table;
use train_station_examples::rl::{
    Environment, Target, World, evaluate, random_actions, run_held_out,
};
use train_station_examples::{ExampleError, Report, ensure, say};

/// Seed of the lanes' start and pickup draws in this program.
const ENVIRONMENT_SEED: u64 = 1;

/// Steps toward the target along the axis direction with the most progress that is not blocked
/// (the observation's neighbor flags). The action index is that direction; the continuous
/// command is its unit vector.
fn scripted(config: &Config, observation: &Tensor) -> Result<Tensor, ExampleError> {
    let (target, blocked) = (config.layout().target, config.layout().blocked);
    let (lanes, axes) = (observation.shape()[0], config.grid.dimensions());
    let to_target = observation.narrow(1, target.start as i64, axes)?;
    let blocked = observation.narrow(1, blocked.start as i64, 2 * axes)?;

    // Progress of the moves +x, -x, +y, -y, ..., with blocked moves pushed far below.
    let progress =
        Tensor::stack(&[&to_target, &to_target.neg()?], 2)?.reshape(&[lanes, 2 * axes])?;
    let best = progress
        .sub(&blocked.mul_scalar(10.0f32)?)?
        .argmax(Some(1), true)?;
    if config.actions == ActionMode::Discrete {
        return Ok(best);
    }
    let commands = command_table(&config.grid)?;
    Ok(commands.index_select(0, &best.reshape(&[lanes])?)?)
}

/// One episode of the scripted controller on a single lane.
#[derive(Default)]
struct Episode {
    /// Position before each step.
    trail: Vec<Mark>,
    delivered: bool,
    discounted_return: f32,
    /// Sum of gamma^t F_t, and gamma^T Phi(s_T) - Phi(s_0), with Phi zero after a delivery.
    shaping_sum: f32,
    potential_gap: f32,
}

fn run_episode(world: &World) -> Result<Episode, ExampleError> {
    let config = world.config();
    let mut environment = Environment::new(world, 1, ENVIRONMENT_SEED)?;
    let start_potential = environment.potential()?.item::<f32>()?;
    let mut episode = Episode::default();
    let mut weight = 1.0;

    for _ in 0..config.episode_limit {
        episode.trail.push(Mark::at(environment.state().0, '*')?);
        let step = environment.step(&scripted(&config, &environment.observation()?)?)?;
        episode.discounted_return += weight * step.reward.item::<f32>()?;
        episode.shaping_sum += weight * step.shaping.item::<f32>()?;
        weight *= config.discount;

        episode.delivered = step.delivered.item::<Bool>()?.to_bool();
        if episode.delivered || step.truncated.item::<Bool>()?.to_bool() {
            episode.potential_gap = weight * step.potential.item::<f32>()? - start_potential;
            break;
        }
    }
    Ok(episode)
}

/// Prints every layer of the map: the terrain, then `trail`, then the pickup, depot and start
/// of lane 0, which later marks overwrite.
fn show(report: &mut Report, world: &World, trail: &[Mark]) -> Result<(), ExampleError> {
    let environment = Environment::new(world, 1, ENVIRONMENT_SEED)?;
    let mut marks = trail.to_vec();
    marks.extend([
        Mark::at(environment.state().1, 'P')?,
        Mark::at(world.depot(), 'G')?,
        Mark::at(environment.state().0, 'A')?,
    ]);

    for layer in 0..world.config().grid.extent(2) {
        let map = render_map(world, layer, &marks)?;
        say!(report, "layer {layer}:\n{map}");
    }
    Ok(())
}

fn step_1_configuration(report: &mut Report, config: &Config) -> Result<(), ExampleError> {
    let (size, layout) = (config.observation_size(), config.layout());
    say!(report, "step 1: the configuration\n{config:?}");
    say!(report, "{size} observation features: {layout:?}");
    let (commands, axes) = (config.action_count(), config.grid.dimensions());
    match config.actions {
        ActionMode::Discrete => say!(report, "actions: one of {commands} discrete commands"),
        ActionMode::Continuous => say!(report, "actions: {axes} continuous commands in [-1, 1]"),
    }
    // The disturbances are Config fields; the optimum below is computed with all of them.
    let (slip, gust, sensor) = (config.slip, config.gust, config.sensor);
    say!(
        report,
        "disturbances: slip {slip}, gust {gust}, sensor noise {sensor} cells"
    );
    Ok(())
}

fn step_2_world(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(report, "step 2: the world from seed {WORLD_SEED}");
    say!(report, "P pickup, G depot, A start; . open , rough # wall");
    show(report, world, &[])
}

fn step_3_scripted(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(report, "step 3: a scripted controller on lane 0");

    let episode = run_episode(world)?;
    show(report, world, &episode.trail)?;

    let (delivered, steps) = (episode.delivered, episode.trail.len());
    say!(report, "delivered: {delivered}, steps: {steps}");
    Ok(())
}

fn step_4_rewards(report: &mut Report, config: &Config) -> Result<(), ExampleError> {
    say!(report, "step 4: sparse versus dense reward");

    for reward in [RewardMode::Sparse, RewardMode::Dense] {
        let world = World::generate(Config { reward, ..*config }, WORLD_SEED)?;
        let episode = run_episode(&world)?;
        let value = episode.discounted_return;
        say!(report, "{reward:?} reward: return {value:.3}");

        // The progress term telescopes, so it adds no preference between policies.
        if reward == RewardMode::Dense {
            let (sum, gap) = (episode.shaping_sum, episode.potential_gap);
            say!(report, "summed shaping {sum:.5}, Phi change {gap:.5}");
            ensure((sum - gap).abs() < 1e-4, "shaping telescopes")?;
        }
    }
    Ok(())
}

fn step_5_episode_ends(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(report, "step 5: terminated, truncated, auto-reset");

    // The lane and step counts belong to the experiment, not to this machine's cores or speed.
    let (config, position) = (world.config(), world.config().layout().position);
    let mut environment = Environment::new(world, 64, ENVIRONMENT_SEED)?;
    let (mut stream, mut log) = (Stream::new(RANDOM_POLICY_SEED), EpisodeLog::new(64)?);
    let mut shown = false;

    for number in 1..=200 {
        let step = environment.step(&random_actions(config, &mut stream, 64)?)?;
        log.record(&step)?;

        // A lane that ended shows its old state in `final_observation` and its new one next.
        let before = step.final_observation.narrow(0, 0, 1)?.to_vec::<f32>()?;
        let after = step.next_observation.narrow(0, 0, 1)?.to_vec::<f32>()?;
        if !shown && before != after {
            let (old, new) = (&before[position.clone()], &after[position.clone()]);
            say!(report, "lane 0 ended at step {number}: {old:?} -> {new:?}");
            shown = true;
        }
    }

    let summary = log.drain()?;
    let episodes = summary.episodes;
    let delivered = (summary.delivery_rate * episodes).round();
    let (limit, timed_out) = (config.episode_limit, episodes - delivered);
    say!(report, "{episodes} episodes ended: {delivered} terminated");
    say!(report, "and {timed_out} truncated at {limit} steps");
    Ok(())
}

fn step_6_determinism(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(report, "step 6: a seed fixes everything");

    // 20 steps of the same random actions; the result is the last observation.
    let run = |seed: u64| -> Result<Vec<u32>, ExampleError> {
        let mut environment = Environment::new(world, 8, seed)?;
        let mut stream = Stream::new(RANDOM_POLICY_SEED);
        for _ in 0..20 {
            environment.step(&random_actions(world.config(), &mut stream, 8)?)?;
        }
        Ok(bits(&environment.observation()?)?)
    };

    let (first, second, other) = (run(ENVIRONMENT_SEED)?, run(ENVIRONMENT_SEED)?, run(2)?);
    let (same, different) = (first == second, first != other);
    say!(
        report,
        "same seed identical: {same}, other seed differs: {different}"
    );
    ensure(same && different, "a seed fixes the run")
}

fn step_7_baselines(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(report, "step 7: reference numbers on 128 held-out episodes");

    let config = world.config();
    let mut stream = Stream::new(RANDOM_POLICY_SEED);
    let random = evaluate(world, |observation| {
        Ok(random_actions(config, &mut stream, observation.shape()[0])?)
    })?;
    let steered = evaluate(world, |observation| scripted(&config, observation))?;

    for (name, result) in [("random", random), ("scripted", steered)] {
        say!(report, "{name:8} {result:.3?}");
    }
    Ok(())
}

fn step_8_best_score(report: &mut Report, world: &World) -> Result<(), ExampleError> {
    say!(
        report,
        "step 8: the best possible score on the same episodes"
    );

    // Exact for cell motion; for glide a bound nobody can beat and a policy that is run for real.
    let config = world.config();
    let target = Target::new(world)?;
    say!(report, "{target}");
    let mut stream = Stream::new(RANDOM_POLICY_SEED);
    let random = run_held_out(world, |observation| {
        Ok(random_actions(config, &mut stream, observation.shape()[0])?)
    })?;
    let steered = run_held_out(world, |observation| scripted(&config, observation))?;
    for (name, episodes) in [("random", &random), ("scripted", &steered)] {
        say!(report, "{name:8} {}", target.compare(episodes));
    }
    Ok(())
}

fn main() -> Result<(), ExampleError> {
    let none = Accepted::default();
    let (arguments, options) = parse_options(env!("CARGO_BIN_NAME"), Preset::Tiny, none)?;
    let mut report = Report::new();

    let config = options.preset.config();
    let world = World::generate(config, WORLD_SEED)?;
    say!(report, "preset: {}", options.preset);

    step_1_configuration(&mut report, &config)?;
    step_2_world(&mut report, &world)?;
    step_3_scripted(&mut report, &world)?;
    step_4_rewards(&mut report, &config)?;
    step_5_episode_ends(&mut report, &world)?;
    step_6_determinism(&mut report, &world)?;
    step_7_baselines(&mut report, &world)?;
    step_8_best_score(&mut report, &world)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
