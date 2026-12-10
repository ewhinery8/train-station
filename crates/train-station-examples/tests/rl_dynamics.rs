//! Environment dynamics against host-side models of the rules: pickups that never equal the
//! depot, terminated and truncated masks, auto-reset, both rewards, the shaping identity, wall
//! sliding, discrete versus continuous parity, Cell motion and the episode statistics.
use train_station::{Bool, Tensor};
use train_station_examples::data::bits;
use train_station_examples::rl::config::{ActionMode, Config, Preset, RewardMode};
use train_station_examples::rl::env::{CAPTURE_RADIUS, STEP_COST};
use train_station_examples::rl::evaluation::EpisodeLog;
use train_station_examples::rl::{Environment, World, evaluate};

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn flags(tensor: &Tensor) -> Vec<bool> {
    let values = tensor.to_vec::<Bool>().unwrap();
    values.iter().map(|flag| flag.to_bool()).collect()
}

/// `[n, 1]` I64 discrete actions.
fn indices(values: &[i64]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[values.len(), 1])
        .unwrap()
}

/// `[lanes, width]` F32 continuous commands.
fn commands(values: &[f32], lanes: usize) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[lanes, values.len() / lanes])
        .unwrap()
}

/// A 5x5 Cell world without walls or wind, so a greedy walker always arrives.
fn open_config(reward: RewardMode) -> Config {
    Config {
        wall_probability: 0.0,
        rough_fraction: 0.5,
        reward,
        ..Preset::Tiny.config().calm()
    }
}

/// Host-side state of every lane before a step, what the step returned and the state after it.
struct Frame {
    position: Vec<f32>,
    pickup: Vec<f32>,
    carrying: Vec<f32>,
    age: Vec<f32>,
    reward: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
    final_observation: Vec<f32>,
    next_observation: Vec<f32>,
    shaping: Vec<f32>,
    potential: Vec<f32>,
    /// Position, pickup, carrying and age after the step (a reset lane shows its new episode).
    after: [Vec<f32>; 4],
}

fn state(environment: &Environment) -> [Vec<f32>; 4] {
    let (position, pickup, carrying, age) = environment.state();
    [host(position), host(pickup), host(carrying), host(age)]
}

/// Steps `lanes` lanes `steps` times; `policy` maps the environment and step number to actions.
fn trajectory(
    world: &World,
    (lanes, steps): (usize, usize),
    mut policy: impl FnMut(&Environment, usize) -> Tensor,
) -> Vec<Frame> {
    let mut environment = Environment::new(world, lanes, 3).unwrap();
    let mut frames = Vec::new();
    for number in 0..steps {
        let [position, pickup, carrying, age] = state(&environment);
        let step = environment.step(&policy(&environment, number)).unwrap();
        frames.push(Frame {
            position,
            pickup,
            carrying,
            age,
            reward: host(&step.reward),
            terminated: flags(&step.terminated),
            truncated: flags(&step.truncated),
            final_observation: host(&step.final_observation),
            next_observation: host(&step.next_observation),
            shaping: host(&step.shaping),
            potential: host(&step.potential),
            after: state(&environment),
        });
    }
    frames
}

/// Discrete actions heading for each lane's target: the axis of the largest component, and its sign.
fn greedy(environment: &Environment, _step: usize) -> Tensor {
    let config = environment.config();
    let observation = host(&environment.observation().unwrap());
    let actions: Vec<i64> = observation
        .chunks(config.observation_size())
        .map(|row| {
            let target = &row[config.layout().target];
            let axis = usize::from(target[1].abs() > target[0].abs());
            (2 * axis + usize::from(target[axis] < 0.0)) as i64
        })
        .collect();
    indices(&actions)
}

fn distance(from: &[f32], to: &[f32]) -> f32 {
    let squares = from
        .iter()
        .zip(to)
        .map(|(first, second)| (first - second).powi(2));
    squares.sum::<f32>().sqrt()
}

/// Lane `lane` of a `[lanes, width]` host table.
fn row(table: &[f32], lane: usize, width: usize) -> &[f32] {
    &table[lane * width..(lane + 1) * width]
}

/// Position features back to cell units: `(feature + 1) extent / 2`.
fn unscale(observation: &[f32], config: &Config) -> Vec<f32> {
    (0..config.grid.dimensions())
        .map(|axis| (observation[axis] + 1.0) * config.grid.extent(axis) as f32 / 2.0)
        .collect()
}

/// `Phi` from its definition: minus the remaining distance over the longest axis.
fn potential(
    config: &Config,
    depot: &[f32],
    (position, pickup, carrying): (&[f32], &[f32], f32),
) -> f32 {
    let remaining = if carrying > 0.5 {
        distance(position, depot)
    } else {
        distance(position, pickup) + distance(pickup, depot)
    };
    -remaining / config.grid.max_extent() as f32
}

#[test]
fn masks_reset_and_dense_reward_follow_the_rules() {
    let config = open_config(RewardMode::Dense);
    let world = World::generate(config, 7).unwrap();
    let (depot, classes) = (host(world.depot()), host(world.classes()));
    let (width, carrying_column) = (config.observation_size(), config.layout().carrying);
    let (mut deliveries, mut resets) = (0, 0);

    for frame in trajectory(&world, (8, 60), greedy) {
        for lane in 0..8 {
            let (position, pickup) = (row(&frame.position, lane, 2), row(&frame.pickup, lane, 2));
            let last = row(&frame.final_observation, lane, width);
            let next_row = row(&frame.next_observation, lane, width);
            let (after, carrying_after) = (unscale(last, &config), last[carrying_column]);
            let (ended, carrying) = (
                frame.terminated[lane] || frame.truncated[lane],
                frame.carrying[lane],
            );

            let delivered = carrying > 0.5 && distance(&after, &depot) < CAPTURE_RADIUS;
            assert_eq!(frame.terminated[lane], delivered);
            assert_eq!(
                frame.truncated[lane],
                frame.age[lane] + 1.0 >= config.episode_limit as f32
            );
            assert!(
                carrying > 0.5 || !frame.terminated[lane],
                "pickup and delivery share a step"
            );

            // reward = bonus + gamma Phi(s') (1 - terminated) - Phi(s) - step cost - effort
            let effort = if classes[position[0] as usize + 5 * position[1] as usize] == 1.0 {
                0.03
            } else {
                0.0
            };
            let next =
                potential(&config, &depot, (&after, pickup, carrying_after)) * config.discount;
            let progress = if delivered { 0.0 } else { next }
                - potential(&config, &depot, (position, pickup, carrying));
            let expected = f32::from(delivered) + progress - STEP_COST - effort;
            assert!(
                (frame.reward[lane] - expected).abs() < 1e-4,
                "{} vs {expected}",
                frame.reward[lane]
            );

            if ended {
                resets += 1;
                deliveries += usize::from(delivered);
                assert_eq!((frame.after[2][lane], frame.after[3][lane]), (0.0, 0.0));
                assert_ne!(last, next_row, "a reset lane shows a new episode");
            } else {
                assert_eq!(frame.after[3][lane], frame.age[lane] + 1.0);
                assert_eq!(row(&frame.after[1], lane, 2), pickup);
                assert!(distance(row(&frame.after[0], lane, 2), &after) < 1e-4);
                assert_eq!(last, next_row, "a lane that continued is untouched");
            }
        }
    }
    assert!(deliveries > 8 && resets >= deliveries);
}

#[test]
fn time_limit_truncates_exactly_and_can_coincide_with_delivery() {
    let config = open_config(RewardMode::Sparse);
    let world = World::generate(config, 7).unwrap();
    let limit = config.episode_limit as usize;
    for (number, frame) in trajectory(&world, (8, 45), |_, _| indices(&[4; 8]))
        .iter()
        .enumerate()
    {
        let at_limit = number % limit == limit - 1;
        assert!(
            frame.truncated.iter().all(|flag| *flag == at_limit),
            "step {number}"
        );
        assert!(frame.terminated.iter().all(|flag| !flag));
    }

    // A one-lane walk delivers at step T; with the limit set to T both masks are set on it.
    let delivery = trajectory(&world, (1, 30), greedy)
        .iter()
        .position(|frame| frame.terminated[0])
        .unwrap();
    let limited = World::generate(
        Config {
            episode_limit: delivery as u32 + 1,
            ..config
        },
        7,
    )
    .unwrap();
    let frame = &trajectory(&limited, (1, delivery + 1), greedy)[delivery];
    assert!(frame.terminated[0] && frame.truncated[0]);
    assert_eq!(frame.reward[0], 1.0);
}

#[test]
fn sparse_reward_is_exactly_the_delivery_bonus() {
    let world = World::generate(open_config(RewardMode::Sparse), 7).unwrap();
    for frame in trajectory(&world, (8, 40), greedy) {
        for lane in 0..8 {
            assert_eq!(frame.reward[lane], f32::from(frame.terminated[lane]));
            assert_eq!((frame.shaping[lane], frame.potential[lane]), (0.0, 0.0));
        }
    }
}

#[test]
fn summed_shaping_telescopes_across_pickup_and_delivery() {
    let config = open_config(RewardMode::Dense);
    let world = World::generate(config, 7).unwrap();
    let mut environment = Environment::new(&world, 1, 3).unwrap();
    let (mut start, mut weight, mut sum, mut episodes) =
        (host(&environment.potential().unwrap())[0], 1.0, 0.0, 0);

    for number in 0..120 {
        let step = environment.step(&greedy(&environment, number)).unwrap();
        sum += weight * host(&step.shaping)[0];
        weight *= config.discount;
        if flags(&step.terminated)[0] || flags(&step.truncated)[0] {
            let gap = weight * host(&step.potential)[0] - start;
            assert!((sum - gap).abs() < 1e-4, "{sum} vs {gap}");
            (start, weight, sum, episodes) = (
                host(&environment.potential().unwrap())[0],
                1.0,
                0.0,
                episodes + 1,
            );
        }
    }
    assert!(episodes >= 4);
}

#[test]
fn pickups_never_equal_the_depot() {
    let world = World::generate(Preset::Tiny.config().calm(), 7).unwrap();
    let depot = host(world.depot());
    for frame in trajectory(&world, (32, 40), |_, _| indices(&[4; 32])) {
        assert!((0..32).all(|lane| row(&frame.after[1], lane, 2) != depot));
    }
}

#[test]
fn walls_and_edges_cancel_one_axis_and_let_the_other_slide() {
    // Cell motion pushed diagonally every step: each axis moves one cell unless its own cell is
    // a wall or off the grid. If both axes are free alone but meet in a wall corner, the lane
    // stays put.
    let config = Config {
        actions: ActionMode::Continuous,
        rough_fraction: 0.0,
        wall_probability: 1.0,
        episode_limit: 1000,
        ..Preset::Tiny.config().calm()
    };
    let world = World::generate(config, 7).unwrap();
    let classes = host(world.classes());
    let free = |x: f32, y: f32| {
        (0.0..5.0).contains(&x)
            && (0.0..5.0).contains(&y)
            && classes[x as usize + 5 * y as usize] != 2.0
    };
    let (mut slid, mut cornered) = (0, 0);

    for frame in trajectory(&world, (16, 12), |_, _| {
        commands(&[1.0, 1.0].repeat(16), 16)
    }) {
        for lane in (0..16).filter(|&lane| !frame.terminated[lane]) {
            let [x, y] = [0, 1].map(|axis| row(&frame.position, lane, 2)[axis]);
            let (x_free, y_free, both_free) =
                (free(x + 1.0, y), free(x, y + 1.0), free(x + 1.0, y + 1.0));
            let expected = if x_free && y_free && !both_free {
                cornered += 1;
                [x, y]
            } else {
                slid += usize::from(x_free != y_free);
                [x + f32::from(x_free), y + f32::from(y_free)]
            };
            assert_eq!(row(&frame.after[0], lane, 2), expected);
        }
    }
    assert!(slid > 0 && cornered > 0, "slid {slid}, cornered {cornered}");

    // Pushed east with discrete actions, lanes end up at a wall or the edge and stay there.
    let walled = Config {
        wall_probability: 1.0,
        episode_limit: 1000,
        ..Preset::Tiny.config().calm()
    };
    let east = trajectory(&World::generate(walled, 7).unwrap(), (16, 20), |_, _| {
        indices(&[0; 16])
    });
    assert_eq!(east[18].after[0], east[19].after[0]);
}

#[test]
fn glide_loses_velocity_only_on_the_blocked_axis() {
    let glide = Config {
        wind_strength: 0.0,
        ..Preset::Small.config().calm()
    };
    let world = World::generate(glide, 7).unwrap();
    let velocity = glide.layout().velocity.unwrap();
    let width = glide.observation_size();
    let mut slid = 0;

    for frame in trajectory(&world, (8, 60), |_, _| commands(&[1.0, 1.0].repeat(8), 8)) {
        for lane in (0..8).filter(|&lane| !frame.terminated[lane] && !frame.truncated[lane]) {
            let (before, after) = (row(&frame.position, lane, 2), row(&frame.after[0], lane, 2));
            let speed = &row(&frame.next_observation, lane, width)[velocity.clone()];
            for axis in 0..2 {
                assert_eq!(
                    after[axis] != before[axis],
                    speed[axis] != 0.0,
                    "axis {axis}"
                );
            }
            slid += usize::from((after[0] != before[0]) != (after[1] != before[1]));
        }
    }
    assert!(slid > 0, "no lane slid along a wall");
}

#[test]
fn discrete_and_continuous_commands_agree_in_glide() {
    let calm = Config {
        wind_strength: 0.0,
        ..Preset::Small.config().calm()
    };
    let discrete = World::generate(
        Config {
            actions: ActionMode::Discrete,
            ..calm
        },
        7,
    )
    .unwrap();
    let continuous = World::generate(
        Config {
            actions: ActionMode::Continuous,
            ..calm
        },
        7,
    )
    .unwrap();
    let table: [[f32; 2]; 5] = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]];
    let mut first = Environment::new(&discrete, 5, 2).unwrap();
    let mut second = Environment::new(&continuous, 5, 2).unwrap();

    for number in 0..30 {
        let picks: Vec<i64> = (0..5).map(|lane| ((lane + number) % 5) as i64).collect();
        let vectors: Vec<f32> = picks
            .iter()
            .flat_map(|&pick| table[pick as usize])
            .collect();
        let by_index = first.step(&indices(&picks)).unwrap();
        let by_vector = second.step(&commands(&vectors, 5)).unwrap();
        assert_eq!(
            bits(&by_index.next_observation).unwrap(),
            bits(&by_vector.next_observation).unwrap()
        );
        assert_eq!(
            bits(&by_index.reward).unwrap(),
            bits(&by_vector.reward).unwrap()
        );
    }
}

#[test]
fn calm_cell_motion_moves_exactly_one_cell_per_command() {
    let world = World::generate(
        Config {
            rough_fraction: 0.0,
            ..open_config(RewardMode::Sparse)
        },
        7,
    )
    .unwrap();
    let table = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]];
    let pick = |lane: usize, number: usize| (lane * 3 + number * 7) % 5;
    let random = |_: &Environment, number: usize| {
        indices(
            &(0..16)
                .map(|lane| pick(lane, number) as i64)
                .collect::<Vec<_>>(),
        )
    };

    for (number, frame) in trajectory(&world, (16, 25), random).iter().enumerate() {
        for lane in (0..16).filter(|&lane| !frame.terminated[lane] && !frame.truncated[lane]) {
            let (before, command) = (row(&frame.position, lane, 2), table[pick(lane, number)]);
            let wanted = [before[0] + command[0], before[1] + command[1]];
            let inside = wanted
                .iter()
                .all(|coordinate| (0.0..5.0).contains(coordinate));
            assert_eq!(
                row(&frame.after[0], lane, 2),
                if inside { &wanted[..] } else { before }
            );
        }
    }
}

#[test]
fn episode_log_and_evaluation_count_first_episodes() {
    let world = World::generate(open_config(RewardMode::Sparse), 7).unwrap();
    let result = evaluate(&world, |observation| {
        Ok(indices(&vec![4; observation.shape()[0]]))
    })
    .unwrap();
    assert_eq!(
        (result.delivery_rate, result.mean_return, result.mean_steps),
        (0.0, 0.0, 30.0)
    );

    let mut environment = Environment::new(&world, 4, 1).unwrap();
    let mut log = EpisodeLog::new(4).unwrap();
    for _ in 0..60 {
        log.record(&environment.step(&indices(&[4; 4])).unwrap())
            .unwrap();
    }
    let summary = log.drain().unwrap();
    assert_eq!(
        (summary.episodes, summary.delivery_rate, summary.mean_return),
        (8.0, 0.0, 0.0)
    );
    assert_eq!(log.drain().unwrap().episodes, 0.0);
}

/// A 5x5 world without walls, mud or wind, so the effect of one disturbance stands alone.
fn bare(base: Config, disturbance: Config) -> Config {
    Config {
        wall_probability: 0.0,
        rough_fraction: 0.0,
        wind_strength: 0.0,
        slip: disturbance.slip,
        gust: disturbance.gust,
        sensor: disturbance.sensor,
        quadratic_drag: disturbance.quadratic_drag,
        ..base.calm()
    }
}

#[test]
fn slip_replaces_the_command_at_the_configured_rate() {
    let slip = 0.3;
    let config = bare(
        Preset::Tiny.config(),
        Config {
            slip,
            ..Preset::Tiny.config().calm()
        },
    );
    let world = World::generate(config, 7).unwrap();
    let lanes = 20_000;
    let mut environment = Environment::new(&world, lanes, 5).unwrap();
    let before = host(environment.state().0);

    // Everyone pushes +x. A lane ends one cell to the right when it did not slip, or slipped to
    // the same command (1 in 5), and the cell is on the grid; no other command moves +x.
    environment.step(&indices(&vec![0; lanes])).unwrap();
    let after = host(environment.state().0);
    let moved: Vec<bool> = (0..lanes)
        .map(|lane| {
            after[2 * lane] - before[2 * lane] == 1.0 && after[2 * lane + 1] == before[2 * lane + 1]
        })
        .collect();
    let room = (0..lanes).filter(|&lane| before[2 * lane] < 4.0).count() as f32;
    let chance = 1.0 - slip + slip / 5.0;
    let expected = room * chance;
    let spread = (room * chance * (1.0 - chance)).sqrt();
    let seen = moved.iter().filter(|&&flag| flag).count() as f32;
    assert!(
        (seen - expected).abs() < 4.0 * spread,
        "{seen} moved, expected {expected} +- {spread}"
    );

    // Without slip every lane with room moves.
    let exact = World::generate(config.calm(), 7).unwrap();
    let mut environment = Environment::new(&exact, lanes, 5).unwrap();
    let before = host(environment.state().0);
    environment.step(&indices(&vec![0; lanes])).unwrap();
    let after = host(environment.state().0);
    for lane in 0..lanes {
        let wanted = if before[2 * lane] < 4.0 { 1.0 } else { 0.0 };
        assert_eq!(after[2 * lane] - before[2 * lane], wanted);
    }
}

#[test]
fn every_disturbance_is_deterministic_per_seed() {
    for preset in Preset::ALL {
        let world = World::generate(preset.config(), 7).unwrap();
        let run = |seed: u64| {
            let mut environment = Environment::new(&world, 16, seed).unwrap();
            let mut stream = train_station_examples::data::Stream::new(5);
            let mut seen = Vec::new();
            for _ in 0..30 {
                let action =
                    train_station_examples::rl::random_actions(world.config(), &mut stream, 16)
                        .unwrap();
                let step = environment.step(&action).unwrap();
                seen.extend(bits(&step.final_observation).unwrap());
                seen.extend(bits(&step.next_observation).unwrap());
            }
            seen
        };
        assert_eq!(run(3), run(3), "{preset}");
        assert_ne!(run(3), run(4), "{preset}");
    }
}

#[test]
fn sensor_noise_changes_what_is_seen_and_not_the_state() {
    let sensor = 0.5;
    let quiet = bare(
        Preset::Small.config(),
        Config {
            sensor: 0.0,
            ..Preset::Small.config().calm()
        },
    );
    let noisy = Config { sensor, ..quiet };
    let (quiet_world, noisy_world) = (
        World::generate(quiet, 7).unwrap(),
        World::generate(noisy, 7).unwrap(),
    );
    let lanes = 4096;
    let mut calm = Environment::new(&quiet_world, lanes, 9).unwrap();
    let mut seen = Environment::new(&noisy_world, lanes, 9).unwrap();
    let mut stream = train_station_examples::data::Stream::new(5);
    let layout = noisy.layout();
    let width = noisy.observation_size();

    let mut errors = Vec::new();
    let mut stable = vec![true; lanes];
    for _ in 0..10 {
        let action = train_station_examples::rl::random_actions(quiet, &mut stream, lanes).unwrap();
        let first = calm.step(&action).unwrap();
        let second = seen.step(&action).unwrap();
        // The true state is bit-identical; the observation differs only in the position and in
        // the target vector derived from it.
        // A lane that delivered is reset from a stream the noise draws shifted, so it diverges:
        // compare only the lanes that have never reset.
        let ages = host(calm.state().3);
        let (left, right) = (host(calm.state().0), host(seen.state().0));
        for lane in 0..lanes {
            stable[lane] &= ages[lane] > 0.0;
            if stable[lane] {
                assert_eq!(left[2 * lane..2 * lane + 2], right[2 * lane..2 * lane + 2]);
            }
        }
        let (clean, blurred) = (
            host(&first.final_observation),
            host(&second.final_observation),
        );
        for lane in (0..lanes).filter(|&lane| stable[lane]) {
            let (clean, blurred) = (
                &clean[lane * width..][..width],
                &blurred[lane * width..][..width],
            );
            for feature in layout.carrying..width {
                assert_eq!(clean[feature], blurred[feature]);
            }
            for axis in 0..2 {
                errors.push((blurred[axis] - clean[axis]) * 5.0);
                let target = layout.target.start + axis;
                assert!(
                    ((blurred[target] - clean[target]) * 10.0
                        + (blurred[axis] - clean[axis]) * 5.0)
                        .abs()
                        < 1e-3
                );
            }
        }
    }
    let count = errors.len() as f32;
    let mean = errors.iter().sum::<f32>() / count;
    let deviation = (errors
        .iter()
        .map(|error| (error - mean).powi(2))
        .sum::<f32>()
        / count)
        .sqrt();
    assert!(
        mean.abs() < 0.02 && (deviation - sensor).abs() < 0.02,
        "mean {mean}, deviation {deviation}"
    );
}

#[test]
fn gusts_are_clipped_noise_on_the_wind_force() {
    let gust = 0.05;
    let config = bare(
        Preset::Small.config(),
        Config {
            gust,
            ..Preset::Small.config().calm()
        },
    );
    let world = World::generate(config, 7).unwrap();
    let lanes = 8192;
    let mut environment = Environment::new(&world, lanes, 2).unwrap();
    let step = environment
        .step(&commands(&vec![0.0; lanes * 2], lanes))
        .unwrap();
    let velocity = host(&step.final_observation);
    let width = config.observation_size();
    let range = config.layout().velocity.unwrap();

    // From rest with no command the new velocity is tanh of the gust alone.
    let values: Vec<f32> = (0..lanes)
        .flat_map(|lane| velocity[lane * width + range.start..lane * width + range.end].to_vec())
        .collect();
    let limit = (2.0 * gust).tanh();
    assert!(values.iter().all(|value| value.abs() <= limit + 1e-6));
    assert!(
        values.iter().any(|value| value.abs() > 0.8 * limit),
        "gusts reach the clip"
    );
    let count = values.len() as f32;
    let deviation = (values.iter().map(|value| value * value).sum::<f32>() / count).sqrt();
    assert!(
        (deviation - gust).abs() < 0.1 * gust,
        "deviation {deviation}"
    );
}

#[test]
fn quadratic_drag_follows_its_formula_and_is_not_linear() {
    let lanes = 512;
    let drag = 0.4;
    let run = |quadratic_drag: f32| {
        let config = bare(
            Preset::Small.config(),
            Config {
                quadratic_drag,
                ..Preset::Small.config().calm()
            },
        );
        let world = World::generate(config, 7).unwrap();
        let mut environment = Environment::new(&world, lanes, 4).unwrap();
        let range = config.layout().velocity.unwrap();
        let width = config.observation_size();
        let mut speeds = vec![0.0f32; lanes * 2];
        let mut trail = Vec::new();
        // Thrust along +x for a few steps, then coast: the speed climbs, then decays.
        for step in 0..12 {
            let push = if step < 6 { 1.0 } else { 0.0 };
            let command: Vec<f32> = (0..lanes).flat_map(|_| [push, 0.0]).collect();
            let before = host(environment.state().0);
            let result = environment.step(&commands(&command, lanes)).unwrap();
            let (after, observed) = (host(environment.state().0), host(&result.final_observation));
            for lane in 0..lanes {
                let velocity = &observed[lane * width + range.start..][..2];
                // Only lanes that moved freely follow the formula: a wall or the edge stops one.
                // A blocked axis loses its velocity, which shows as an exact 0 that the formula
                // would not give.
                let free = (0..2).all(|axis| {
                    let moved = after[2 * lane + axis] - before[2 * lane + axis];
                    (moved - velocity[axis]).abs() < 1e-5 && (velocity[axis] != 0.0 || axis == 1)
                });
                if free {
                    for axis in 0..2 {
                        let previous = speeds[2 * lane + axis];
                        let command = if axis == 0 { push } else { 0.0 };
                        let raw = previous * (1.0 - 0.15)
                            - quadratic_drag * previous * previous.abs()
                            + 0.25 * command;
                        assert!(
                            (velocity[axis] - raw.tanh()).abs() < 1e-5,
                            "lane {lane} axis {axis}: {} vs {} (previous {previous}, push {command})",
                            velocity[axis],
                            raw.tanh()
                        );
                        trail.push(previous.abs());
                    }
                }
                speeds[2 * lane..2 * lane + 2].copy_from_slice(velocity);
            }
        }
        trail
    };
    let with = run(drag);
    assert!(
        with.len() > 2000,
        "enough lanes moved freely: {}",
        with.len()
    );
    // The same thrust ends faster without the squared term, so the drag is not linear.
    let top = |trail: &[f32]| trail.iter().copied().fold(0.0f32, f32::max);
    assert!(top(&run(0.0)) > top(&with) + 0.05);
}
