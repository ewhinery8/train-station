//! The replay buffer: wraparound against a model of the cursor and valid rows, sampling that
//! never reads an unwritten row, samples that are copies, rejected chunks, and the collection
//! loop's layout.
use train_station::{BOOL_DTYPE, Bool, I64_DTYPE, Tensor};
use train_station_examples::data::Stream;
use train_station_examples::rl::config::{ActionMode, Config, Preset};
use train_station_examples::rl::evaluation::EpisodeLog;
use train_station_examples::rl::replay::{ActionKind, ReplayBuffer, Transitions, collect};
use train_station_examples::rl::{Environment, World, random_actions};

const FEATURES: usize = 3;

/// Rows with ids `first..first + count`, each id at least 1 so an unwritten row (all zeros) is
/// recognizable: reward `id`, action `id % 4`, every observation feature `id`, every final
/// observation feature `id + 0.5`, terminated at even ids.
fn rows(first: usize, count: usize) -> Transitions {
    let ids: Vec<f32> = (first..first + count).map(|id| id as f32).collect();
    let column = |values: Vec<f32>| {
        Tensor::from_slice(&values)
            .unwrap()
            .reshape(&[count, 1])
            .unwrap()
    };
    let wide = |offset: f32| {
        let values: Vec<f32> = ids.iter().flat_map(|id| [id + offset; FEATURES]).collect();
        Tensor::from_slice(&values)
            .unwrap()
            .reshape(&[count, FEATURES])
            .unwrap()
    };
    let even: Vec<f32> = ids.iter().map(|id| f32::from(id % 2.0 == 0.0)).collect();
    let actions: Vec<f32> = ids.iter().map(|id| id % 4.0).collect();

    Transitions {
        observations: wide(0.0),
        actions: column(actions).cast(&I64_DTYPE).unwrap(),
        rewards: column(ids.clone()),
        final_observations: wide(0.5),
        terminated: column(even).cast(&BOOL_DTYPE).unwrap(),
    }
}

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn buffer(capacity: usize) -> ReplayBuffer {
    ReplayBuffer::new(capacity, FEATURES, ActionKind::Index).unwrap()
}

#[test]
fn pushes_wrap_and_keep_the_newest_rows() {
    let mut replay = buffer(5);
    assert!(replay.is_empty());

    replay.push(&rows(1, 3)).unwrap();
    assert_eq!(
        (replay.cursor(), replay.len(), replay.is_full()),
        (3, 3, false)
    );
    assert_eq!(host(&replay.tables().rewards)[..3], [1.0, 2.0, 3.0]);

    // Rows 4 and 5 fill slots 3 and 4; rows 6 and 7 wrap to slots 0 and 1.
    replay.push(&rows(4, 4)).unwrap();
    assert_eq!(
        (replay.cursor(), replay.len(), replay.is_full()),
        (2, 5, true)
    );
    assert_eq!(host(&replay.tables().rewards), [6.0, 7.0, 3.0, 4.0, 5.0]);

    // Every field of a slot belongs to the same row.
    let tables = replay.tables();
    assert_eq!(host(&tables.observations)[..FEATURES], [6.0; FEATURES]);
    assert_eq!(
        host(&tables.final_observations)[..FEATURES],
        [6.5; FEATURES]
    );
    assert_eq!(tables.actions.to_vec::<i64>().unwrap(), [2, 3, 3, 0, 1]);
    let flags: Vec<bool> = tables
        .terminated
        .to_vec::<Bool>()
        .unwrap()
        .iter()
        .map(|flag| flag.to_bool())
        .collect();
    assert_eq!(flags, [true, false, false, true, false]);

    // A chunk as large as the buffer replaces everything and advances the cursor by its length.
    replay.push(&rows(10, 5)).unwrap();
    assert_eq!((replay.cursor(), replay.len()), (2, 5));
    assert_eq!(
        host(&replay.tables().rewards),
        [13.0, 14.0, 10.0, 11.0, 12.0]
    );
}

#[test]
fn samples_come_only_from_written_rows() {
    let mut replay = buffer(50);
    replay.push(&rows(1, 3)).unwrap();
    let mut stream = Stream::new(9);

    for _ in 0..20 {
        let batch = replay.sample(&mut stream, 64).unwrap();
        assert_eq!(batch.observations.shape(), [64, FEATURES]);
        assert_eq!(batch.actions.shape(), [64, 1]);
        assert!(
            host(&batch.rewards)
                .iter()
                .all(|reward| [1.0, 2.0, 3.0].contains(reward))
        );
    }

    // The sampler leaves the buffer alone and is not constant.
    assert_eq!(replay.len(), 3);
    let batch = host(&replay.sample(&mut stream, 64).unwrap().rewards);
    assert!(batch.iter().any(|reward| *reward != batch[0]));
}

#[test]
fn a_sample_is_a_copy() {
    let mut replay = buffer(4);
    replay.push(&rows(1, 4)).unwrap();
    let before = replay.sample(&mut Stream::new(3), 16).unwrap();
    let expected = host(&before.rewards);

    replay.push(&rows(100, 4)).unwrap();
    assert_eq!(host(&before.rewards), expected);

    let after = replay.sample(&mut Stream::new(3), 16).unwrap();
    assert!(host(&after.rewards).iter().all(|reward| *reward >= 100.0));
}

#[test]
fn a_bad_chunk_or_sample_changes_nothing() {
    let mut replay = buffer(4);
    replay.push(&rows(1, 2)).unwrap();

    assert!(
        replay.push(&rows(10, 5)).is_err(),
        "more rows than the capacity"
    );
    let mut narrow = rows(10, 1);
    narrow.observations = Tensor::zeros(&[1, FEATURES + 1]).unwrap();
    assert!(replay.push(&narrow).is_err(), "wrong feature count");
    let mut floats = rows(10, 1);
    floats.actions = floats.actions.cast(&train_station::F32_DTYPE).unwrap();
    assert!(replay.push(&floats).is_err(), "wrong action dtype");
    assert_eq!((replay.cursor(), replay.len()), (2, 2));
    assert_eq!(host(&replay.tables().rewards), [1.0, 2.0, 0.0, 0.0]);

    assert!(
        buffer(4).sample(&mut Stream::new(1), 8).is_err(),
        "empty buffer"
    );
    assert!(
        replay.sample(&mut Stream::new(1), 0).is_err(),
        "empty batch"
    );
}

#[test]
fn vector_actions_keep_their_width() {
    let mut replay = ReplayBuffer::new(4, FEATURES, ActionKind::Vector(2)).unwrap();
    let mut chunk = rows(1, 2);
    chunk.actions = Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    replay.push(&chunk).unwrap();

    let batch = replay.sample(&mut Stream::new(5), 8).unwrap();
    assert_eq!(batch.actions.shape(), [8, 2]);
    assert!(
        replay.push(&rows(3, 1)).is_err(),
        "index actions do not fit vector rows"
    );
}

#[test]
fn collection_returns_one_step_major_chunk() {
    let config = Config {
        actions: ActionMode::Discrete,
        ..Preset::Tiny.config()
    };
    let world = World::generate(config, 7).unwrap();
    let (lanes, steps) = (6, 5);
    let mut environment = Environment::new(&world, lanes, 1).unwrap();
    let mut log = EpisodeLog::new(lanes).unwrap();
    let mut noise = Stream::new(2);
    let start = environment.observation().unwrap();

    let chunk = collect((&mut environment, &mut log), steps, |observation| {
        Ok(random_actions(config, &mut noise, observation.shape()[0])?)
    })
    .unwrap();

    let features = config.observation_size();
    assert_eq!(chunk.rows(), steps * lanes);
    assert_eq!(chunk.observations.shape(), [steps * lanes, features]);
    assert_eq!(chunk.final_observations.shape(), [steps * lanes, features]);
    assert_eq!(chunk.actions.shape(), [steps * lanes, 1]);
    assert_eq!(chunk.terminated.shape(), [steps * lanes, 1]);

    // Row `t * lanes + lane` is lane `lane` at step `t`: step 0 starts from the first observation.
    assert_eq!(
        host(&chunk.observations)[..lanes * features],
        host(&start)[..]
    );
    // Each step starts where the previous one ended, unless the lane was reset.
    let (observations, finals) = (host(&chunk.observations), host(&chunk.final_observations));
    let (next, ended) = (
        &observations[lanes * features..],
        &finals[..(steps - 1) * lanes * features],
    );
    let continued = next
        .iter()
        .zip(ended)
        .filter(|(next, ended)| next == ended)
        .count();
    assert!(
        continued * 2 > next.len(),
        "most rows continue the previous step"
    );
}
