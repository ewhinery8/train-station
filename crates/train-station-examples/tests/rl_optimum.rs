//! The reference optimum against independent models and the real environment: the exact cell
//! optimum against a breadth-first search, the transition model against the batched environment,
//! the glide bound and the reference policy against executed episodes, unsolvable episodes and
//! determinism.
use std::collections::{HashMap, VecDeque};

use train_station::{Bool, Tensor};
use train_station_examples::data::Stream;
use train_station_examples::rl::config::{
    ActionMode, Config, EVALUATION_SEED, Preset, RewardMode, WORLD_SEED,
};
use train_station_examples::rl::evaluation::{EVALUATION_LANES, RANDOM_POLICY_SEED};
use train_station_examples::rl::optimum::{
    CellModel, Kind, held_out_starts, mean_optimal_return, optimum_for, reference_policy,
    solvable_fraction,
};
use train_station_examples::rl::world::command_table;
use train_station_examples::rl::{
    Environment, Target, World, evaluate_against, random_actions, run_held_out,
};

/// The scripted controller of the `environments` program: the unblocked axis direction that most
/// reduces the distance to the target.
fn scripted(config: &Config, observation: &Tensor) -> Tensor {
    let (target, blocked) = (config.layout().target, config.layout().blocked);
    let (lanes, axes) = (observation.shape()[0], config.grid.dimensions());
    let to_target = observation.narrow(1, target.start as i64, axes).unwrap();
    let blocked = observation
        .narrow(1, blocked.start as i64, 2 * axes)
        .unwrap();
    let progress = Tensor::stack(&[&to_target, &to_target.neg().unwrap()], 2)
        .unwrap()
        .reshape(&[lanes, 2 * axes])
        .unwrap();
    let best = progress
        .sub(&blocked.mul_scalar(10.0f32).unwrap())
        .unwrap()
        .argmax(Some(1), true)
        .unwrap();
    if config.actions == ActionMode::Discrete {
        return best;
    }
    let commands = command_table(&config.grid).unwrap();
    commands
        .index_select(0, &best.reshape(&[lanes]).unwrap())
        .unwrap()
}

fn world_of(config: Config) -> World {
    World::generate(config, WORLD_SEED).unwrap()
}

/// A 5x5 Cell world with pillars at every odd-odd cell, no mud, no wind and no disturbance: the
/// map is known by hand and every move succeeds.
fn hand_built() -> Config {
    Config {
        wall_probability: 1.0,
        rough_fraction: 0.0,
        ..Preset::Tiny.config().calm()
    }
}

/// Fewest moves between two cells of the hand-built map by breadth-first search over free
/// neighbors, written without the library's graph code.
fn shortest(from: (i32, i32), to: (i32, i32)) -> u32 {
    let wall = |(x, y): (i32, i32)| {
        !(0..5).contains(&x) || !(0..5).contains(&y) || (x % 2 == 1 && y % 2 == 1)
    };
    let mut seen = HashMap::from([(from, 0u32)]);
    let mut queue = VecDeque::from([from]);
    while let Some(cell) = queue.pop_front() {
        if cell == to {
            return seen[&cell];
        }
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let next = (cell.0 + dx, cell.1 + dy);
            if !wall(next) && !seen.contains_key(&next) {
                seen.insert(next, seen[&cell] + 1);
                queue.push_back(next);
            }
        }
    }
    unreachable!("the free cells of the hand-built map are connected")
}

fn cell_of(point: [f32; 3]) -> (i32, i32) {
    (point[0].floor() as i32, point[1].floor() as i32)
}

#[test]
fn exact_optimum_equals_a_breadth_first_search_on_a_hand_built_map() {
    let config = hand_built();
    let world = world_of(config);
    let walls = world.walls().to_vec::<f32>().unwrap();
    for (cell, &wall) in walls.iter().enumerate() {
        let (x, y) = (cell % 5, cell / 5);
        assert_eq!(wall > 0.0, x % 2 == 1 && y % 2 == 1);
    }

    let depot = world.depot().to_vec::<f32>().unwrap();
    let depot = cell_of([depot[0], depot[1], 0.0]);
    let starts = held_out_starts(&world).unwrap();
    let references = optimum_for(&world, &starts).unwrap();
    assert_eq!(starts.len(), EVALUATION_LANES);
    for (start, reference) in starts.iter().zip(&references) {
        let (from, pickup) = (cell_of(start.position), cell_of(start.pickup));
        // The pickup needs a step even when the lane starts on it; delivery needs a later step.
        let steps = shortest(from, pickup).max(1) + shortest(pickup, depot);
        assert_eq!(reference.kind, Kind::Exact);
        assert_eq!(reference.optimal_steps, steps as f32);
        assert_eq!(reference.delivery, 1.0);
        let expected = config.discount.powi(steps as i32 - 1);
        assert!((reference.optimal_return - expected).abs() < 1e-5);
    }
}

#[test]
fn unreachable_deliveries_count_as_zero_delivery() {
    let config = Config {
        episode_limit: 4,
        ..hand_built()
    };
    let world = world_of(config);
    let depot = world.depot().to_vec::<f32>().unwrap();
    let depot = cell_of([depot[0], depot[1], 0.0]);
    let starts = held_out_starts(&world).unwrap();
    let references = optimum_for(&world, &starts).unwrap();

    let mut solvable = 0;
    for (start, reference) in starts.iter().zip(&references) {
        let pickup = cell_of(start.pickup);
        let steps = shortest(cell_of(start.position), pickup).max(1) + shortest(pickup, depot);
        if steps <= 4 {
            solvable += 1;
            assert_eq!(reference.delivery, 1.0);
        } else {
            assert_eq!(reference.delivery, 0.0);
            assert_eq!(
                (reference.optimal_return, reference.optimal_steps),
                (0.0, 4.0)
            );
        }
    }
    assert!(
        0 < solvable && solvable < starts.len(),
        "the limit splits the episodes"
    );
    let fraction = solvable_fraction(&references);
    assert!((fraction - solvable as f32 / starts.len() as f32).abs() < 1e-6);

    // A policy that never moves earns nothing on the solvable episodes: ratio 0, not NaN.
    let target = Target::new(&world).unwrap();
    let idle = evaluate_against(&world, &target, |observation| {
        Ok(Tensor::from_slice(&vec![4i64; observation.shape()[0]])?
            .reshape(&[observation.shape()[0], 1])?)
    })
    .unwrap();
    assert_eq!((idle.ratio, idle.evaluation.delivery_rate), (0.0, 0.0));
    assert!((idle.optimal_delivery - fraction).abs() < 1e-6);
}

/// Cell index of lane `lane` in a `[lanes, 2]` host table of positions on the 5x5 grid.
fn cells_of(table: &[f32]) -> Vec<usize> {
    table
        .chunks(2)
        .map(|point| point[0].floor() as usize + 5 * point[1].floor() as usize)
        .collect()
}

#[test]
fn the_cell_model_matches_the_batched_environment() {
    // Slip, mud, a fractional wind and walls: every part of the transition is random or shared.
    let lanes = 16_384;
    for reward in [RewardMode::Sparse, RewardMode::Dense] {
        let config = Config {
            wind_strength: 0.3,
            reward,
            ..Preset::Tiny.config()
        };
        let world = world_of(config);
        let model = CellModel::new(&world).unwrap();
        let actions = config.action_count();

        let mut environment = Environment::new(&world, lanes, 11).unwrap();
        let mut stream = Stream::new(RANDOM_POLICY_SEED);
        let action = random_actions(config, &mut stream, lanes).unwrap();
        let choices = action.to_vec::<i64>().unwrap();
        let (position, pickup, _, _) = environment.state();
        let before = cells_of(&position.to_vec::<f32>().unwrap());
        let pickups = cells_of(&pickup.to_vec::<f32>().unwrap());
        let step = environment.step(&action).unwrap();
        let (position, _, carrying, _) = environment.state();
        let after = cells_of(&position.to_vec::<f32>().unwrap());
        let carried = carrying.to_vec::<f32>().unwrap();
        let rewards = step.reward.to_vec::<f32>().unwrap();
        let ended = step.truncated.to_vec::<Bool>().unwrap();
        assert!(ended.iter().all(|flag| !flag.to_bool()));

        let mut counts: HashMap<(usize, usize, usize), u32> = HashMap::new();
        let mut groups: HashMap<(usize, usize), u32> = HashMap::new();
        for lane in 0..lanes {
            let action = choices[lane] as usize;
            let outcomes = model.outcomes(before[lane], action);
            assert!(
                outcomes.iter().any(|&(_, target)| target == after[lane]),
                "lane {lane} reached a cell the model says is impossible"
            );
            let picked = carried[lane] > 0.5;
            assert_eq!(picked, after[lane] == pickups[lane]);
            let expected = model.reward((pickups[lane], before[lane], false), after[lane]);
            assert!(
                (rewards[lane] - expected).abs() < 1e-5,
                "lane {lane} reward"
            );
            *counts
                .entry((before[lane], action, after[lane]))
                .or_default() += 1;
            *groups.entry((before[lane], action)).or_default() += 1;
        }

        // Frequencies of every outcome of every well-sampled (cell, action) pair.
        let mut checked = 0;
        for (&(cell, action), &total) in &groups {
            if total < 100 || model.outcomes(cell, action).is_empty() {
                continue;
            }
            for &(chance, target) in model.outcomes(cell, action) {
                let seen = counts.get(&(cell, action, target)).copied().unwrap_or(0);
                let frequency = seen as f32 / total as f32;
                let error = 4.5 * (chance * (1.0 - chance) / total as f32).sqrt() + 0.01;
                assert!(
                    (frequency - chance).abs() < error,
                    "cell {cell} action {action} -> {target}: {frequency} vs {chance}"
                );
                checked += 1;
            }
        }
        assert!(checked > 200 && groups.len() > 40 && actions == 5);
    }
}

/// Every step of every episode of a policy is never better than the optimum it is paired with.
fn assert_never_beats(config: Config, name: &str) {
    let world = world_of(config);
    let target = Target::new(&world).unwrap();
    let mut stream = Stream::new(RANDOM_POLICY_SEED);
    let random = run_held_out(&world, |observation| {
        Ok(random_actions(config, &mut stream, observation.shape()[0])?)
    })
    .unwrap();
    let steered = run_held_out(&world, |observation| Ok(scripted(&config, observation))).unwrap();
    let reference = target.reference_run();

    let mut runs = vec![("random", &random), ("scripted", &steered)];
    runs.extend(reference.map(|run| ("reference", run)));
    for (policy, episodes) in runs {
        if target.kind() == Kind::Bound {
            // A bound cannot be beaten by any single episode.
            for (lane, reference) in target.references().iter().enumerate() {
                let earned = episodes.discounted_returns[lane];
                assert!(
                    earned <= reference.optimal_return + 1e-4,
                    "{name} {policy} lane {lane}: {earned} beats the bound {}",
                    reference.optimal_return
                );
                assert!(!episodes.delivered[lane] || reference.delivery == 1.0);
                assert!(
                    episodes.steps[lane] >= reference.optimal_steps || !episodes.delivered[lane]
                );
            }
        } else {
            // The exact value is an expectation, so only the mean over episodes is bound by it.
            let comparison = target.compare(episodes);
            let margin = 3.0 * comparison.return_error;
            assert!(
                comparison.policy_return <= comparison.optimal_return + margin,
                "{name} {policy}: {comparison}"
            );
        }
    }
    let best = mean_optimal_return(target.references());
    assert!(best.is_finite() && target.references().len() == EVALUATION_LANES);
}

#[test]
fn no_policy_beats_the_optimum_or_the_bound_on_any_preset() {
    for preset in Preset::ALL {
        assert_never_beats(preset.config(), preset.name());
    }
}

#[test]
fn the_bound_holds_under_the_most_favorable_disturbance_and_without_any() {
    let base = Preset::Small.config();
    assert_never_beats(base.calm(), "small calm");
    // Strong gusts help as often as they hurt; the bound grants every one of them.
    assert_never_beats(Config { gust: 0.12, ..base }, "small gusty");
    assert_never_beats(
        Config {
            slip: 0.5,
            ..Preset::Volume.config()
        },
        "volume slippery",
    );
}

#[test]
fn the_reference_policy_is_achievable_and_matches_independent_accounting() {
    for preset in [Preset::Small, Preset::Volume] {
        let config = preset.config();
        let world = world_of(config);
        let target = Target::new(&world).unwrap();
        let claimed = target
            .reference_run()
            .expect("glide worlds carry a reference run");

        // Replay the policy step by step, discounting on the host, without `run_held_out`.
        let mut policy = reference_policy(&world).unwrap();
        let mut environment = Environment::new(&world, EVALUATION_LANES, EVALUATION_SEED).unwrap();
        let mut observation = environment.observation().unwrap();
        let mut alive = [true; EVALUATION_LANES];
        let mut earned = vec![0.0f32; EVALUATION_LANES];
        let mut weight = 1.0f32;
        for _ in 0..config.episode_limit {
            let step = environment.step(&policy(&observation).unwrap()).unwrap();
            let rewards = step.reward.to_vec::<f32>().unwrap();
            let terminated = step.terminated.to_vec::<Bool>().unwrap();
            let truncated = step.truncated.to_vec::<Bool>().unwrap();
            for lane in 0..EVALUATION_LANES {
                if alive[lane] {
                    earned[lane] += weight * rewards[lane];
                    alive[lane] = !(terminated[lane].to_bool() || truncated[lane].to_bool());
                }
            }
            weight *= config.discount;
            observation = step.next_observation;
        }
        for (lane, &replayed) in earned.iter().enumerate() {
            let claim = claimed.discounted_returns[lane];
            assert!(
                (replayed - claim).abs() < 1e-4,
                "{preset} lane {lane}: {replayed} vs {claim}"
            );
            assert!(replayed <= target.references()[lane].optimal_return + 1e-4);
        }
    }

    let world = world_of(Preset::Volume.config());
    let target = Target::new(&world).unwrap();
    let delivered = target.reference_run().unwrap().summary().delivery_rate;
    assert!(
        delivered > 0.9,
        "the reference policy delivers on volume: {delivered}"
    );
}

#[test]
fn everything_is_deterministic() {
    for preset in Preset::ALL {
        let world = world_of(preset.config());
        let starts = held_out_starts(&world).unwrap();
        assert_eq!(starts, held_out_starts(&world).unwrap());
        assert_eq!(
            optimum_for(&world, &starts).unwrap(),
            optimum_for(&world, &starts).unwrap()
        );
        let (first, second) = (Target::new(&world).unwrap(), Target::new(&world).unwrap());
        assert_eq!(first.references(), second.references());
        assert_eq!(first.reference_run(), second.reference_run());
    }
}
