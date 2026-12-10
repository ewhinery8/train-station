//! Resume equals uninterrupted execution bit for bit, inference versus training artifacts, and
//! rejection of every kind of damaged or mismatched checkpoint before the model changes.
mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use train_station::io::{
    ApplicationFields, Archive, ArchiveOptions, ArchiveProfile, IoErrorKind, Limits, LoadContext,
    save_archive,
};
use train_station::{CpuExecutionOptions, ErrorKind, Tensor, default_runtime};
use train_station_examples::ExampleError;
use train_station_examples::Mismatch;
use train_station_examples::checkpoint::{
    load_inference, restore_checkpoint, save_checkpoint, save_inference,
};
use train_station_examples::optimizers::{AdamW, AdamWSettings};
use train_station_examples::tamper::{Alteration, tamper};
use train_station_examples::training::TrainingState;

use support::{bits, scratch, values};

const BATCH: usize = 8;

/// Every checkpointed value as exact bits, including AMSGrad maxima.
fn fingerprint(state: &TrainingState) -> Vec<u64> {
    let mut tensors: Vec<&Tensor> = state.model.parameters.iter().collect();
    tensors.extend([&state.normalization.mean, &state.normalization.std]);
    tensors.extend(state.optimizer.first_moment());
    tensors.extend(state.optimizer.second_moment());
    tensors.extend(state.optimizer.second_moment_max());

    let mut words = vec![
        state.step,
        state.generator.seed(),
        state.generator.counter(),
    ];
    words.push(state.batch as u64);
    words.extend(state.optimizer.steps());

    let settings = state.optimizer.settings();
    words.extend(
        [
            settings.learning_rate,
            settings.beta1,
            settings.beta2,
            settings.epsilon,
            settings.weight_decay,
        ]
        .map(|value| u64::from(value.to_bits())),
    );
    words.push(u64::from(settings.amsgrad));

    for tensor in tensors {
        words.extend(bits(tensor).into_iter().map(u64::from));
    }

    words
}

fn advance(state: &mut TrainingState, until: u64) -> Vec<u32> {
    let mut losses = Vec::new();

    while state.step < until {
        losses.push(values(&state.update().unwrap())[0].to_bits());
    }

    losses
}

fn checkpoint_after(directory: &Path, updates: u64) -> (PathBuf, TrainingState) {
    let mut state = TrainingState::initial(BATCH, 0.1).unwrap();
    advance(&mut state, updates);
    let path = directory.join("checkpoint.tsb");
    save_checkpoint(&path, &state).unwrap();
    (path, state)
}

#[test]
fn resume_equals_the_uninterrupted_run_for_every_split() {
    let directory = scratch("resume");
    let mut uninterrupted = TrainingState::initial(BATCH, 0.1).unwrap();
    let all_losses = advance(&mut uninterrupted, 6);

    for split in 1..6u64 {
        let (path, _) = checkpoint_after(&directory, split);
        let mut resumed = TrainingState::blank(BATCH).unwrap();
        restore_checkpoint(&path, &mut resumed).unwrap();

        assert_eq!(resumed.step, split);

        let losses = advance(&mut resumed, 6);
        assert_eq!(
            losses,
            all_losses[split as usize..],
            "split {split}: losses"
        );
        assert_eq!(
            fingerprint(&resumed),
            fingerprint(&uninterrupted),
            "split {split}"
        );
    }
}

#[test]
fn fresh_process_resume_matches_every_loss_and_complete_archive() {
    const CHILD_DIRECTORY: &str = "TS_CHECKPOINT_RESUME_CHILD_DIRECTORY";
    const CHILD_WORKERS: &str = "TS_CHECKPOINT_RESUME_CHILD_WORKERS";
    const TEST: &str = "fresh_process_resume_matches_every_loss_and_complete_archive";

    let workers = std::env::var(CHILD_WORKERS).map_or(1, |value| value.parse().unwrap());
    default_runtime()
        .unwrap()
        .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(workers))
        .unwrap();

    if let Some(directory) = std::env::var_os(CHILD_DIRECTORY) {
        let directory = PathBuf::from(directory);
        let mut resumed = TrainingState::blank(BATCH).unwrap();
        restore_checkpoint(&directory.join("interrupted.tsb"), &mut resumed).unwrap();

        let losses: Vec<u8> = advance(&mut resumed, 6)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        fs::write(directory.join("losses.bin"), losses).unwrap();
        save_checkpoint(&directory.join("resumed.tsb"), &resumed).unwrap();

        return;
    }

    let directory = scratch("fresh process résumé");
    for amsgrad in [false, true] {
        let build = || {
            let mut state = TrainingState::initial(BATCH, 0.1).unwrap();
            let settings = AdamWSettings {
                amsgrad,
                ..state.optimizer.settings()
            };
            state.optimizer = AdamW::new(settings, &state.model.parameters).unwrap();
            state
        };

        let mut uninterrupted = build();
        let losses = advance(&mut uninterrupted, 6);
        let expected = directory.join("uninterrupted.tsb");
        save_checkpoint(&expected, &uninterrupted).unwrap();
        let expected = fs::read(expected).unwrap();

        for split in 1..6 {
            let mut interrupted = build();
            advance(&mut interrupted, split);
            save_checkpoint(&directory.join("interrupted.tsb"), &interrupted).unwrap();
            drop(interrupted);

            for workers in [1, 4] {
                let output = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
                    .env(CHILD_DIRECTORY, &directory)
                    .env(CHILD_WORKERS, workers.to_string())
                    .output()
                    .unwrap();

                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));

                let expected_losses: Vec<u8> = losses[split as usize..]
                    .iter()
                    .flat_map(|loss| loss.to_le_bytes())
                    .collect();

                assert_eq!(
                    fs::read(directory.join("losses.bin")).unwrap(),
                    expected_losses
                );
                assert_eq!(
                    fs::read(directory.join("resumed.tsb")).unwrap(),
                    expected,
                    "split {split}, amsgrad={amsgrad}: all payloads, digests and manifest fields"
                );
            }
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn amsgrad_state_round_trips_and_resumes() {
    let directory = scratch("amsgrad");
    let settings = AdamWSettings {
        learning_rate: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.01,
        amsgrad: true,
    };

    let build = || {
        let mut state = TrainingState::initial(BATCH, 0.1).unwrap();
        state.optimizer = AdamW::new(settings, &state.model.parameters).unwrap();
        state
    };

    let mut uninterrupted = build();
    advance(&mut uninterrupted, 5);
    let mut first_leg = build();
    advance(&mut first_leg, 2);

    let path = directory.join("amsgrad.tsb");
    save_checkpoint(&path, &first_leg).unwrap();

    let mut resumed = TrainingState::blank(BATCH).unwrap();
    restore_checkpoint(&path, &mut resumed).unwrap();

    assert!(resumed.optimizer.settings().amsgrad);
    assert_eq!(resumed.optimizer.second_moment_max().len(), 2);

    advance(&mut resumed, 5);
    assert_eq!(fingerprint(&resumed), fingerprint(&uninterrupted));
}

#[test]
fn restored_adam_clocks_beyond_i32_resume_bitwise_with_and_without_amsgrad() {
    let directory = scratch("large-adam-clock");
    for amsgrad in [false, true] {
        let mut uninterrupted = TrainingState::initial(BATCH, 0.1).unwrap();
        let settings = AdamWSettings {
            amsgrad,
            ..uninterrupted.optimizer.settings()
        };
        let optimizer = &uninterrupted.optimizer;

        uninterrupted.optimizer = AdamW::from_parts(
            settings,
            vec![i32::MAX as u64; 2],
            [
                optimizer.first_moment().to_vec(),
                optimizer.second_moment().to_vec(),
                if amsgrad {
                    optimizer.second_moment().to_vec()
                } else {
                    vec![]
                },
            ],
        )
        .unwrap();
        uninterrupted.step = i32::MAX as u64;

        let path = directory.join("large-clock.tsb");
        save_checkpoint(&path, &uninterrupted).unwrap();

        let mut resumed = TrainingState::blank(BATCH).unwrap();
        restore_checkpoint(&path, &mut resumed).unwrap();

        assert_eq!(fingerprint(&resumed), fingerprint(&uninterrupted));
        let until = uninterrupted.step + 3;
        assert_eq!(
            advance(&mut resumed, until),
            advance(&mut uninterrupted, until)
        );
        assert_eq!(fingerprint(&resumed), fingerprint(&uninterrupted));
    }
}

#[test]
fn restored_parameters_are_new_leaves_that_record() {
    let directory = scratch("leaves");
    let (path, _) = checkpoint_after(&directory, 2);

    let mut target = TrainingState::blank(BATCH).unwrap();
    let old_weight = target.model.weight().clone();
    restore_checkpoint(&path, &mut target).unwrap();
    target.update().unwrap();

    assert!(old_weight.grad().is_none(), "the old leaf is not revived");
    assert_eq!(values(&old_weight), [0.0; 4], "and keeps its blank value");
    assert_ne!(values(target.model.weight()), [0.0; 4]);
}

#[test]
fn inference_and_training_artifacts_are_distinct() {
    let directory = scratch("kinds");
    let (checkpoint, state) = checkpoint_after(&directory, 3);
    let inference = directory.join("inference.tsb");
    save_inference(&inference, &state.model, &state.normalization).unwrap();

    let archive = Archive::open_file(&inference, Limits::default()).unwrap();
    let names: Vec<&str> = archive.entries().iter().map(|entry| entry.name()).collect();

    assert_eq!(
        names,
        [
            "model.bias",
            "model.weight",
            "normalization.mean",
            "normalization.std"
        ]
    );
    assert!(archive.metadata().application().get("rng.seed").is_none());
    assert!(
        Archive::open_file(&checkpoint, Limits::default())
            .unwrap()
            .entries()
            .len()
            > names.len()
    );

    let (model, normalization) = load_inference(&inference).unwrap();
    let runtime_input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[1, 4])
        .unwrap();
    let live = state
        .model
        .forward(&state.normalization.apply(&runtime_input).unwrap())
        .unwrap();
    let loaded = model
        .forward(&normalization.apply(&runtime_input).unwrap())
        .unwrap();

    assert_eq!(
        bits(&live),
        bits(&loaded),
        "predictions are exact after reload"
    );

    let error = loaded.sum().unwrap().backward().err().unwrap();
    assert_eq!(
        error.kind(),
        ErrorKind::Gradient,
        "an inference reload records nothing"
    );

    let mut target = TrainingState::blank(BATCH).unwrap();
    let before = fingerprint(&target);
    let error = restore_checkpoint(&inference, &mut target).err().unwrap();
    assert!(
        matches!(error, ExampleError::Checkpoint(Mismatch::Manifest, _)),
        "{error}"
    );
    assert_eq!(fingerprint(&target), before);

    let error = load_inference(&checkpoint).err().unwrap();
    assert!(
        matches!(error, ExampleError::Checkpoint(Mismatch::Manifest, _)),
        "{error}"
    );
}

fn expected_rejection(alteration: Alteration) -> impl Fn(&ExampleError) -> bool {
    move |error| match (alteration, error) {
        (Alteration::RenameEntry, ExampleError::Checkpoint(Mismatch::EntryName, _))
        | (Alteration::ReshapeWeight, ExampleError::Checkpoint(Mismatch::EntryShape, _))
        | (Alteration::RetypeWeight, ExampleError::Checkpoint(Mismatch::EntryDtype, _))
        | (Alteration::Version, ExampleError::Checkpoint(Mismatch::Version, _))
        | (Alteration::Dimension, ExampleError::Checkpoint(Mismatch::Manifest, _)) => true,
        (Alteration::Truncate, ExampleError::Persistence(io)) => {
            io.kind() == IoErrorKind::MalformedData
        }
        (Alteration::FlipByte, ExampleError::Persistence(io)) => {
            io.kind() == IoErrorKind::Integrity
        }
        _ => false,
    }
}

#[test]
fn every_alteration_is_rejected_by_class_without_touching_the_model() {
    let directory = scratch("tamper");
    let (path, _) = checkpoint_after(&directory, 3);

    for alteration in Alteration::ALL {
        let damaged = directory.join("damaged.tsb");
        tamper(&path, &damaged, alteration).unwrap();

        let mut target = TrainingState::blank(BATCH).unwrap();
        let before = fingerprint(&target);

        let error = restore_checkpoint(&damaged, &mut target).expect_err("rejected");
        assert!(
            expected_rejection(alteration)(&error),
            "{}: {error}",
            alteration.label()
        );
        assert_eq!(
            fingerprint(&target),
            before,
            "{}: model changed",
            alteration.label()
        );
        assert!(target.model.weight().grad().is_none());
    }
}

fn rewrite(source: &Path, destination: &Path, edit: impl Fn(&str, &str) -> Option<String>) {
    let runtime = default_runtime().unwrap();
    let mut archive = Archive::open_file(source, Limits::default()).unwrap();
    let mut fields = ApplicationFields::new();

    for (key, value) in archive.metadata().application().iter() {
        if let Some(value) = edit(key, value) {
            fields.insert(key, value).unwrap();
        }
    }

    let entries = archive.load_all(&LoadContext::new(&runtime)).unwrap();
    let borrowed: Vec<(&str, &Tensor)> = entries
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();

    let options = ArchiveOptions::default()
        .with_profile(ArchiveProfile::TrainStationV1)
        .with_digests(true)
        .with_application(fields);
    save_archive(destination, &borrowed, &options).unwrap();
}

#[test]
fn every_manifest_field_is_validated_before_any_mutation() {
    let directory = scratch("manifest");
    let (path, _) = checkpoint_after(&directory, 2);
    let damaged = directory.join("damaged.tsb");
    let archive = Archive::open_file(&path, Limits::default()).unwrap();

    for (missing, _) in archive.metadata().application().iter() {
        rewrite(&path, &damaged, |field, value| {
            (field != missing).then(|| value.to_owned())
        });

        let mut target = TrainingState::initial(BATCH, 0.2).unwrap();
        advance(&mut target, 1);
        let before = fingerprint(&target);

        assert!(
            restore_checkpoint(&damaged, &mut target).is_err(),
            "missing {missing}"
        );
        assert_eq!(fingerprint(&target), before, "missing {missing}");
    }

    let edits: [(&str, Option<&str>); 18] = [
        ("rng.algorithm", Some("another generator")),
        ("rng.seed", Some("not a number")),
        ("rng.counter", None),
        ("data.batch", Some("9")),
        ("step", Some("-1")),
        ("optimizer.name", Some("sgd")),
        ("optimizer.learning_rate", Some("fast")),
        ("optimizer.learning_rate", Some("NaN")),
        ("optimizer.learning_rate", Some("-0.1")),
        ("optimizer.beta1", Some("1.5")),
        ("optimizer.beta2", Some("1")),
        ("optimizer.epsilon", Some("0")),
        ("optimizer.weight_decay", Some("inf")),
        ("optimizer.steps", Some("2")),
        ("optimizer.amsgrad", Some("maybe")),
        ("example.kind", Some("inference")),
        ("example.format", Some("elsewhere")),
        ("model.name", Some("mlp")),
    ];

    for (key, replacement) in edits {
        rewrite(&path, &damaged, |field, value| {
            if field != key {
                Some(value.to_owned())
            } else {
                replacement.map(str::to_owned)
            }
        });

        let mut target = TrainingState::blank(BATCH).unwrap();
        let before = fingerprint(&target);
        let error = restore_checkpoint(&damaged, &mut target).expect_err(key);

        assert!(
            matches!(error, ExampleError::Checkpoint(Mismatch::Manifest, _)),
            "{key}: {error}"
        );
        assert_eq!(fingerprint(&target), before, "{key}");
    }

    // A matching manifest still loads (the rewrite itself is lossless).
    rewrite(&path, &damaged, |_, value| Some(value.to_owned()));
    let mut target = TrainingState::blank(BATCH).unwrap();
    restore_checkpoint(&damaged, &mut target).unwrap();

    // A batch size different from the checkpoint's is a mismatch of the application, too.
    let mut other_batch = TrainingState::blank(BATCH + 1).unwrap();
    let error = restore_checkpoint(&path, &mut other_batch).err().unwrap();
    assert!(matches!(
        error,
        ExampleError::Checkpoint(Mismatch::Manifest, _)
    ));
}

#[test]
fn truncation_anywhere_and_foreign_files_are_rejected() {
    let directory = scratch("truncate");
    let (path, _) = checkpoint_after(&directory, 2);
    let bytes = fs::read(&path).unwrap();
    let damaged = directory.join("damaged.tsb");
    let lengths = [0, 1, 7, 8, 100, bytes.len() / 2, bytes.len() - 1];

    for length in lengths {
        fs::write(&damaged, &bytes[..length]).unwrap();
        let mut target = TrainingState::blank(BATCH).unwrap();
        let before = fingerprint(&target);

        let error = restore_checkpoint(&damaged, &mut target).expect_err("truncated");
        assert!(
            matches!(error, ExampleError::Persistence(_)),
            "length {length}: {error}"
        );
        assert_eq!(fingerprint(&target), before, "length {length}");
    }

    fs::write(&damaged, "this is not a checkpoint").unwrap();
    let mut target = TrainingState::blank(BATCH).unwrap();
    assert!(restore_checkpoint(&damaged, &mut target).is_err());
    assert!(restore_checkpoint(&directory.join("missing.tsb"), &mut target).is_err());
}
