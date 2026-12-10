//! Model archives (round trip in a fresh runtime, rejected files leave the store unchanged),
//! the minibatch sampler and the generated tasks, against independent checks.
mod support;

use std::collections::HashSet;
use std::fs;

use train_station::Tensor;
use train_station::io::IoErrorKind;
use train_station_examples::artifact::{Manifest, load_model, read_words, save_model};
use train_station_examples::data::{Sampler, Stream};
use train_station_examples::layers::Activation;
use train_station_examples::layers::feedforward::Feedforward;
use train_station_examples::layers::norm::BatchNorm;
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::tamper::{Alteration, tamper};
use train_station_examples::tasks::{BAR_CLASSES, IMAGE_EDGE, bars, rings};
use train_station_examples::{ExampleError, Mismatch};

use support::{bits, scratch, values};

fn model(widths: &[usize], init: Initializer) -> (Feedforward, BatchNorm, Parameters) {
    let mut builder = Builder::new(init);
    let body = Feedforward::new(&mut builder, "body", (widths, Activation::Tanh)).unwrap();
    let norm = BatchNorm::new(&mut builder, "norm", 3).unwrap();
    (body, norm, builder.finish())
}

fn manifest(width: usize) -> Manifest {
    Manifest::new("test").with("model.width", width)
}

fn fingerprint(store: &Parameters) -> Vec<Vec<u32>> {
    store
        .entries()
        .iter()
        .map(|(_, tensor)| bits(tensor))
        .collect()
}

#[test]
fn a_saved_model_reloads_bit_exactly_in_a_fresh_runtime_with_state_and_extras() {
    let (body, norm, mut store) = model(&[2, 3, 3], Initializer::random(1));
    *store.buffer_mut(norm.running_mean) = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();

    let inputs = Tensor::from_slice(&[0.5f32, -1.0, 2.0, 0.25])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let reference = body.forward(&store, &inputs).unwrap();

    let path = scratch("roundtrip").join("model.tsb");
    save_model(&path, &manifest(3), (&store, &[("reference", &reference)])).unwrap();
    let want = (bits(&reference), fingerprint(&store));

    // A new thread owns a fresh default runtime: nothing is shared with the saving side.
    let thread_path = path.clone();
    let reloaded = std::thread::spawn(move || {
        let (body, _, mut blank) = model(&[2, 3, 3], Initializer::Blank);
        let extras = load_model(
            &thread_path,
            &manifest(3),
            (&mut blank, &[("reference", &[2, 3])]),
        )
        .unwrap();

        let inputs = Tensor::from_slice(&[0.5f32, -1.0, 2.0, 0.25])
            .unwrap()
            .reshape(&[2, 2])
            .unwrap();
        let logits = body.forward(&blank, &inputs).unwrap();

        (bits(&logits), fingerprint(&blank), bits(&extras[0]))
    })
    .join()
    .unwrap();

    assert_eq!(reloaded.0, want.0, "reloaded predictions");
    assert_eq!(reloaded.1, want.1, "every parameter and state tensor");
    assert_eq!(reloaded.2, want.0, "extras round trip");
}

#[test]
fn damaged_or_mismatched_files_are_rejected_before_the_store_changes() {
    let (_, _, store) = model(&[2, 3, 3], Initializer::random(2));
    let directory = scratch("rejected");
    let path = directory.join("model.tsb");
    save_model(&path, &manifest(3), (&store, &[])).unwrap();

    let good = fs::read(&path).unwrap();
    let mut flipped = good.clone();
    *flipped.last_mut().unwrap() ^= 1;
    let truncated = good[..good.len() / 2].to_vec();

    let cases: Vec<(&str, Vec<u8>, Manifest, Vec<usize>)> = vec![
        ("flipped payload byte", flipped, manifest(3), vec![2, 3, 3]),
        ("truncated file", truncated, manifest(3), vec![2, 3, 3]),
        (
            "manifest dimension",
            good.clone(),
            manifest(4),
            vec![2, 3, 3],
        ),
        (
            "other program",
            good.clone(),
            Manifest::new("other").with("model.width", 3),
            vec![2, 3, 3],
        ),
        ("entry shape", good.clone(), manifest(3), vec![2, 4, 3]),
    ];

    for (name, bytes, expected, widths) in cases {
        let damaged = directory.join("damaged.tsb");
        fs::write(&damaged, bytes).unwrap();
        let (_, _, mut target) = model(&widths, Initializer::random(3));
        let before = fingerprint(&target);

        let error = load_model(&damaged, &expected, (&mut target, &[])).err();

        assert!(error.is_some(), "{name} must be rejected");
        assert_eq!(
            before,
            fingerprint(&target),
            "{name}: the store is unchanged"
        );
    }

    // An extra entry the file lacks is an entry-name rejection.
    let (_, _, mut target) = model(&[2, 3, 3], Initializer::random(3));

    let missing = load_model(
        &path,
        &manifest(3),
        (&mut target, &[("reference", &[2, 3])]),
    );

    assert!(matches!(missing, Err(ExampleError::Checkpoint(..))));
}

#[test]
fn integers_in_the_header_round_trip_exactly_and_a_wrong_count_is_rejected() {
    let (_, _, store) = model(&[2, 3, 3], Initializer::random(4));
    let key = [u64::MAX, 1 << 53 | 1];
    let manifest = manifest(3)
        .with_words("key", &key)
        .with_words("steps", &[0, 7, 7]);
    let path = scratch("words").join("model.tsb");
    save_model(&path, &manifest, (&store, &[])).unwrap();

    assert_eq!(read_words(&path, "key", 2).unwrap(), key);
    assert_eq!(read_words(&path, "steps", 3).unwrap(), [0, 7, 7]);

    for (name, count) in [("key", 3), ("steps", 2), ("absent", 1)] {
        let error = read_words(&path, name, count).unwrap_err();
        assert!(
            matches!(error, ExampleError::Checkpoint(Mismatch::Manifest, _)),
            "{name}: {error}"
        );
    }
}

#[test]
fn a_model_file_with_another_version_or_a_flipped_byte_is_rejected_by_class() {
    let (_, _, store) = model(&[2, 3, 3], Initializer::random(5));
    let directory = scratch("model-tamper");
    let path = directory.join("model.tsb");
    save_model(&path, &manifest(3), (&store, &[])).unwrap();

    for alteration in [Alteration::Version, Alteration::FlipByte] {
        let damaged = directory.join("damaged.tsb");
        tamper(&path, &damaged, alteration).unwrap();
        let (_, _, mut target) = model(&[2, 3, 3], Initializer::Blank);
        let before = fingerprint(&target);

        let error = load_model(&damaged, &manifest(3), (&mut target, &[])).unwrap_err();

        let by_class = match alteration {
            Alteration::Version => matches!(error, ExampleError::Checkpoint(Mismatch::Version, _)),
            _ => {
                matches!(&error, ExampleError::Persistence(io) if io.kind() == IoErrorKind::Integrity)
            }
        };
        assert!(by_class, "{}: {error}", alteration.label());
        assert_eq!(before, fingerprint(&target), "the store is unchanged");
    }
}

#[test]
fn the_sampler_covers_distinct_rows_in_fixed_batches_and_replays_by_key() {
    let mut sampler = Sampler::new(5, 10, 3);
    assert_eq!((sampler.batches_per_epoch(), sampler.batch()), (3, 3));

    let epoch: Vec<Vec<i64>> = sampler
        .epoch()
        .unwrap()
        .iter()
        .map(|batch| batch.to_vec::<i64>().unwrap())
        .collect();
    let flat: Vec<i64> = epoch.iter().flatten().copied().collect();
    assert_eq!(flat.len(), 9, "the partial batch is dropped");
    assert_eq!(
        flat.iter().collect::<HashSet<_>>().len(),
        9,
        "rows are distinct within an epoch"
    );
    assert!(flat.iter().all(|&row| (0..10).contains(&row)));
    assert!(epoch.iter().all(|batch| batch.len() == 3));

    let second: Vec<i64> = sampler
        .epoch()
        .unwrap()
        .iter()
        .flat_map(|batch| batch.to_vec::<i64>().unwrap())
        .collect();
    assert_ne!(flat, second, "the next epoch is a new shuffle");

    let replay: Vec<i64> = Sampler::new(5, 10, 3)
        .epoch()
        .unwrap()
        .iter()
        .flat_map(|batch| batch.to_vec::<i64>().unwrap())
        .collect();
    assert_eq!(flat, replay, "the same seed replays");

    assert_eq!(
        sampler.key().counter(),
        18,
        "two shuffles reserve 9 counters each"
    );
    assert_eq!(
        Sampler::new(1, 4, 100).batch(),
        4,
        "batch is clamped to the sample count"
    );
}

#[test]
fn rings_labels_follow_the_geometric_rule_and_bars_hold_one_line_of_their_class() {
    let (points, labels) = rings(&mut Stream::new(3), 200).unwrap();
    let coordinates = values(&points);
    let classes = labels.to_vec::<i64>().unwrap();

    for (pair, &class) in coordinates.chunks(2).zip(&classes) {
        let outside = f64::from(pair[0]).powi(2) + f64::from(pair[1]).powi(2) > 1.0;
        assert_eq!(class, i64::from(outside));
    }

    assert!(classes.contains(&0) && classes.contains(&1));

    let (images, kinds) = bars(&mut Stream::new(4), (90, 0.0)).unwrap();
    assert_eq!(images.shape(), &[90, IMAGE_EDGE, IMAGE_EDGE, 1]);
    let pixels = values(&images);
    let kinds = kinds.to_vec::<i64>().unwrap();

    for class in 0..BAR_CLASSES as i64 {
        assert!(kinds.contains(&class), "class {class} occurs");
    }

    for (image, &kind) in pixels.chunks(IMAGE_EDGE * IMAGE_EDGE).zip(&kinds) {
        let at = |row: usize, column: usize| image[row * IMAGE_EDGE + column];
        let lit = image.iter().filter(|&&value| value == 1.0).count();

        assert!(
            image.iter().all(|&value| value == 0.0 || value == 1.0),
            "noise 0 gives exact bars"
        );

        match kind {
            0 => assert!(
                (0..IMAGE_EDGE).any(|row| (0..IMAGE_EDGE).all(|column| at(row, column) == 1.0))
                    && lit == IMAGE_EDGE
            ),
            1 => assert!(
                (0..IMAGE_EDGE).any(|column| (0..IMAGE_EDGE).all(|row| at(row, column) == 1.0))
                    && lit == IMAGE_EDGE
            ),
            _ => {
                // A diagonal row - column = shift, shift in -2..=2: 8 - |shift| lit pixels.
                let shift = (0..IMAGE_EDGE)
                    .flat_map(|row| (0..IMAGE_EDGE).map(move |column| (row, column)))
                    .find(|&(row, column)| at(row, column) == 1.0)
                    .map(|(row, column)| row as i64 - column as i64)
                    .unwrap();
                assert!((-2..=2).contains(&shift));
                assert_eq!(lit as i64, IMAGE_EDGE as i64 - shift.abs());
                assert!(
                    (0..IMAGE_EDGE)
                        .all(|row| (0..IMAGE_EDGE).all(|column| (at(row, column) == 1.0)
                            == (row as i64 - column as i64 == shift)))
                );
            }
        }
    }
}
