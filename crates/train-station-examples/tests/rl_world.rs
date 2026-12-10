//! The world and its observations: the observation layout, determinism of generation and
//! stepping, connectivity of the free cells, the map rendering and the option parser. Every
//! check is deterministic.
use train_station::Tensor;
use train_station_examples::data::{Stream, bits};
use train_station_examples::rl::config::{ActionMode, Config, Motion, Preset};
use train_station_examples::rl::env::floor;
use train_station_examples::rl::evaluation::RANDOM_POLICY_SEED;
use train_station_examples::rl::options::{Accepted, parse_arguments};
use train_station_examples::rl::render::{Mark, render_map};
use train_station_examples::rl::{Environment, World, random_actions};

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

/// Whether every non-wall cell is reachable from one of them by axis moves.
fn is_connected(world: &World) -> bool {
    let grid = world.config().grid;
    let classes = host(world.classes());
    let start = classes.iter().position(|class| *class != 2.0).unwrap();
    let mut reached = vec![false; classes.len()];
    let mut pending = vec![start];
    reached[start] = true;

    while let Some(cell) = pending.pop() {
        for axis in 0..grid.dimensions() {
            let (stride, coordinate) = (
                grid.stride(axis),
                cell / grid.stride(axis) % grid.extent(axis),
            );
            let below = (coordinate > 0).then(|| cell - stride);
            let above = (coordinate + 1 < grid.extent(axis)).then(|| cell + stride);
            for neighbor in below.into_iter().chain(above) {
                if classes[neighbor] != 2.0 && !reached[neighbor] {
                    reached[neighbor] = true;
                    pending.push(neighbor);
                }
            }
        }
    }
    let free = classes.iter().filter(|class| **class != 2.0).count();
    free == world.free_cells() && reached.iter().filter(|flag| **flag).count() == free
}

#[test]
fn floor_of_negative_values_rounds_down() {
    let values = Tensor::from_slice(&[-0.3f32, 0.3, -1.0, 2.5, -2.5]).unwrap();
    assert_eq!(host(&floor(&values).unwrap()), [-1.0, 0.0, -1.0, 2.0, -3.0]);
}

#[test]
fn observation_width_matches_config_and_layout() {
    for preset in Preset::ALL {
        let world = World::generate(preset.config(), 7).unwrap();
        let config = world.config();
        let observation = Environment::new(&world, 4, 1)
            .unwrap()
            .observation()
            .unwrap();
        let layout = config.layout();
        let dimensions = config.grid.dimensions();

        assert_eq!(observation.shape(), [4, config.observation_size()]);
        assert_eq!(layout.blocked.end, config.observation_size());
        assert_eq!(layout.position.len(), dimensions);
        assert_eq!(layout.blocked.len(), 2 * dimensions);
        assert_eq!(layout.velocity.is_some(), config.motion == Motion::Glide);
        for lane in host(&observation).chunks(config.observation_size()) {
            assert!(
                lane[layout.position.clone()]
                    .iter()
                    .all(|value| value.abs() <= 1.0)
            );
            assert_eq!(lane[layout.carrying], 0.0);
        }
    }
}

#[test]
fn generation_and_stepping_are_deterministic() {
    let config = Preset::Small.config();
    let world = World::generate(config, 7).unwrap();
    let again = World::generate(config, 7).unwrap();
    let other = World::generate(config, 8).unwrap();
    assert_eq!(bits(world.table()).unwrap(), bits(again.table()).unwrap());
    assert_eq!(bits(world.walls()).unwrap(), bits(again.walls()).unwrap());
    assert_ne!(bits(world.table()).unwrap(), bits(other.table()).unwrap());

    let run = |seed: u64| {
        let mut environment = Environment::new(&world, 8, seed).unwrap();
        let mut stream = Stream::new(RANDOM_POLICY_SEED);
        let mut rewards = Vec::new();
        for _ in 0..20 {
            let actions = random_actions(config, &mut stream, 8).unwrap();
            rewards.extend(bits(&environment.step(&actions).unwrap().reward).unwrap());
        }
        (bits(&environment.observation().unwrap()).unwrap(), rewards)
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

#[test]
fn free_cells_are_connected_and_the_depot_is_free() {
    for seed in 0..6 {
        for wall_probability in [0.3, 0.6, 1.0] {
            let config = Config {
                wall_probability,
                ..Preset::Volume.config()
            };
            let world = World::generate(config, seed).unwrap();
            assert!(is_connected(&world));

            let (depot, grid) = (host(world.depot()), config.grid);
            let cell: usize = (0..3)
                .map(|axis| depot[axis] as usize * grid.stride(axis))
                .sum();
            assert_ne!(host(world.classes())[cell], 2.0);
        }
    }
}

#[test]
fn rendering_has_the_expected_shape_and_marks_the_depot() {
    let world = World::generate(Preset::Tiny.config(), 7).unwrap();
    let depot = host(world.depot());
    let text = render_map(
        &world,
        0,
        &[Mark {
            position: [depot[0], depot[1], 0.0],
            glyph: 'G',
        }],
    )
    .unwrap();
    let lines: Vec<&str> = text.lines().collect();

    assert_eq!(lines.len(), 6);
    assert!(
        lines[1..]
            .iter()
            .all(|line| line.chars().count() == 9 + 3 + 9)
    );
    let line: Vec<char> = lines[1 + 4 - depot[1] as usize].chars().collect();
    assert_eq!(line[2 * depot[0] as usize], 'G');
}

#[test]
fn options_parse_preset_actions_and_reject_the_rest() {
    let arguments = |values: &[&str]| {
        values
            .iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
    };
    let all = (Preset::Small, Accepted { actions: true });
    let none = (Preset::Small, Accepted::default());

    let given = arguments(&["--preset", "volume", "--actions", "discrete"]);
    let (_, options) = parse_arguments("program", all, given).unwrap();
    assert_eq!(
        (options.preset, options.actions),
        (Preset::Volume, Some(ActionMode::Discrete))
    );

    let (_, options) = parse_arguments("program", none, arguments(&[])).unwrap();
    assert_eq!((options.preset, options.actions), (Preset::Small, None));
    for rejected in [
        &["--preset", "huge"][..],
        &["--actions", "discrete"],
        &["--preset"],
    ] {
        assert!(parse_arguments("program", none, arguments(rejected)).is_err());
    }
}

#[test]
fn the_disturbance_fields_are_validated_and_calm_switches_them_off() {
    for preset in Preset::ALL {
        let config = preset.config();
        assert!(
            config.slip > 0.0 && config.sensor > 0.0,
            "{preset} is disturbed by default"
        );
        let calm = config.calm();
        assert_eq!(
            (calm.slip, calm.gust, calm.sensor, calm.quadratic_drag),
            (0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            Config {
                slip: 0.0,
                gust: 0.0,
                sensor: 0.0,
                quadratic_drag: 0.0,
                ..config
            },
            calm
        );
    }

    let base = Preset::Small.config();
    let invalid = [
        Config { slip: 1.5, ..base },
        Config { slip: -0.1, ..base },
        Config { gust: -1.0, ..base },
        Config {
            gust: f32::NAN,
            ..base
        },
        Config {
            sensor: f32::INFINITY,
            ..base
        },
        Config {
            quadratic_drag: 0.41,
            ..base
        },
        Config {
            quadratic_drag: -0.1,
            ..base
        },
    ];
    for config in invalid {
        assert!(
            World::generate(config, 7).is_err(),
            "{config:?} should be rejected"
        );
    }
    assert!(
        World::generate(
            Config {
                quadratic_drag: 0.4,
                slip: 1.0,
                ..base
            },
            7
        )
        .is_ok()
    );
}
