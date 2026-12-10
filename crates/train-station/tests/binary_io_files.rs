#![cfg(feature = "io")]

//! Files and the application checkpoint contract of binary archives: write faults, atomic
//! replace, unusual paths, unwinding codecs and the checkpoint manifest.
mod binary_support;
use std::fs;
use std::io::{self, Write};

use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, Durability, IoErrorKind, Limits, LoadContext,
    TensorIo, save_archive, write_archive,
};
use train_station::{Tensor, default_runtime};

use binary_support::sample::sample_tensors;
use binary_support::{
    Padded, borrowed, from_wire, hex, names, padded_registry, padded_runtime, padded_tensor,
    scratch, table_tensors, wire_of,
};

/// Succeeds until `budget` bytes were accepted, then fails; flush can fail independently.
struct Budget {
    written: Vec<u8>,
    budget: usize,
    fail_flush: bool,
}

impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let room = self.budget - self.written.len();
        if room == 0 {
            return Err(io::Error::other("injected write fault"));
        }
        let count = bytes.len().min(room);
        self.written.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.fail_flush {
            Err(io::Error::other("injected flush fault"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn write_and_flush_faults_at_every_offset_report_io() {
    let tensors = table_tensors(&[binary_support::PORTABLE[9], binary_support::WIDE[0]]);
    for digests in [false, true] {
        let options = ArchiveOptions::default().with_digests(digests);
        let mut whole = Vec::new();
        write_archive(&mut whole, &borrowed(&tensors), &options).unwrap();

        for budget in 0..whole.len() {
            let mut writer = Budget {
                written: Vec::new(),
                budget,
                fail_flush: false,
            };

            let error = write_archive(&mut writer, &borrowed(&tensors), &options).err();
            let error = error.unwrap_or_else(|| panic!("fault at {budget} not observed"));
            assert_eq!(
                error.kind(),
                IoErrorKind::Io,
                "budget {budget} digests {digests}"
            );
            assert!(writer.written.len() <= budget);
        }

        let mut writer = Budget {
            written: Vec::new(),
            budget: usize::MAX,
            fail_flush: true,
        };
        assert_eq!(
            write_archive(&mut writer, &borrowed(&tensors), &options)
                .err()
                .unwrap()
                .kind(),
            IoErrorKind::Io
        );

        // A full budget reproduces the bytes exactly.
        let mut writer = Budget {
            written: Vec::new(),
            budget: whole.len(),
            fail_flush: false,
        };
        write_archive(&mut writer, &borrowed(&tensors), &options).unwrap();
        assert_eq!(writer.written, whole);
    }
}

#[test]
fn files_replace_atomically_and_keep_the_old_destination_on_precommit_failure() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let directory = scratch("files");
    let path = directory.join("model.safetensors");
    let tensors = sample_tensors();

    for (durability, digests) in [(Durability::Flush, false), (Durability::Sync, true)] {
        let options = ArchiveOptions::default()
            .with_durability(durability)
            .with_digests(digests);
        save_archive(&path, &borrowed(&tensors), &options).unwrap();

        let mut expected = Vec::new();
        write_archive(&mut expected, &borrowed(&tensors), &options).unwrap();
        assert_eq!(
            fs::read(&path).unwrap(),
            expected,
            "file bytes equal the generic writer's"
        );

        let mut archive = Archive::open_file(&path, Limits::default()).unwrap();
        assert_eq!(archive.load_all(&context).unwrap().len(), 5);
    }

    assert_eq!(
        names(&directory),
        ["model.safetensors"],
        "no temporary left"
    );

    let before = fs::read(&path).unwrap();
    // Plan-time rejection (portable cannot hold i128) never touches the destination or creates a temp.
    let portable = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);
    assert_eq!(
        save_archive(&path, &borrowed(&tensors), &portable)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::UnsupportedCodec
    );

    // Late codec failure after the temporary was filled: old file kept, temporary removed.
    let padded_rt = padded_runtime();
    let registry = padded_registry();
    let mut values = vec![Padded { tag: 1, value: 1 }; 70_000];
    values.push(Padded { tag: 255, value: 0 });
    let bad = padded_tensor(&padded_rt, &values);
    let late = ArchiveOptions::new(&registry).with_digests(true);
    assert!(save_archive(&path, &[("p", &bad)], &late).is_err());

    // Replacement refused (destination is a directory): FileCommit, old file kept elsewhere.
    let occupied = directory.join("occupied");
    fs::create_dir(&occupied).unwrap();
    let error = save_archive(&occupied, &borrowed(&tensors), &ArchiveOptions::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), IoErrorKind::FileCommit);

    let missing = directory.join("absent").join("model.safetensors");
    assert_eq!(
        save_archive(&missing, &borrowed(&tensors), &ArchiveOptions::default())
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Io
    );

    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(names(&directory), ["model.safetensors", "occupied"]);

    // Single-tensor path helpers.
    let single = directory.join("one.safetensors");
    let tensor = from_wire("f32", &[2], &hex("00000080 4523c17f"));
    tensor
        .save_binary(&single, &ArchiveOptions::default())
        .unwrap();
    assert_eq!(
        wire_of(&Tensor::load_binary(&single, &context).unwrap()),
        wire_of(&tensor)
    );
    assert_eq!(
        Tensor::load_binary(directory.join("none"), &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Io
    );

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn unicode_spaced_and_long_paths_save_select_and_load_and_an_open_reader_keeps_its_snapshot() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let root = scratch("paths");
    let tensors = sample_tensors();
    let long = format!("{}.safetensors", "ü".repeat(120));

    for (directory, name) in [
        ("with space", "model v1.safetensors"),
        ("naïve-模型-🚂", "权重 ✓.safetensors"),
        ("plain", long.as_str()),
    ] {
        let directory = root.join(directory);
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join(name);

        for (durability, digests) in [(Durability::Flush, false), (Durability::Sync, true)] {
            let options = ArchiveOptions::default()
                .with_durability(durability)
                .with_digests(digests);
            save_archive(&path, &borrowed(&tensors), &options).unwrap();

            let mut archive = Archive::open_file(&path, Limits::default()).unwrap();
            let picked = archive.load(&["w4", "w2"], &context).unwrap();
            assert_eq!(picked.len(), 2);
            assert_eq!(archive.load_all(&context).unwrap().len(), 5);
        }

        assert_eq!(names(&directory), [name], "no temporary left in {name}");
    }

    // Unix keeps the replaced inode alive for an open reader, so its checked loads still see
    // the old snapshot while a fresh open sees the new file. Windows share-mode behavior is
    // native-Windows evidence (R10.02h), not asserted here.
    #[cfg(unix)]
    {
        let path = root.join("plain").join("snapshot.safetensors");
        let old = [("w4", &tensors[3].1)];
        let options = ArchiveOptions::default().with_digests(true);
        save_archive(&path, &old, &options).unwrap();
        let mut reader = Archive::open_file(&path, Limits::default()).unwrap();
        let new = [("w2", &tensors[1].1)];
        save_archive(&path, &new, &options).unwrap();

        assert_eq!(reader.entries().len(), 1);
        assert_eq!(reader.load(&["w4"], &context).unwrap().len(), 1);
        let fresh = Archive::open_file(&path, Limits::default()).unwrap();
        assert!(fresh.entry("w2").is_some() && fresh.entry("w4").is_none());
    }

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_codec_unwind_during_a_save_keeps_the_old_file_and_removes_the_temporary() {
    let directory = scratch("unwind");
    let path = directory.join("model.safetensors");
    let tensors = sample_tensors();
    save_archive(&path, &borrowed(&tensors), &ArchiveOptions::default()).unwrap();
    let before = fs::read(&path).unwrap();

    let runtime = padded_runtime();
    let registry = padded_registry();
    let mut values = vec![Padded { tag: 1, value: 1 }; 70_000];
    values.push(Padded { tag: 254, value: 0 });
    let bad = padded_tensor(&runtime, &values);
    let options = ArchiveOptions::new(&registry);

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        save_archive(&path, &[("p", &bad)], &options)
    }));

    assert!(unwound.is_err(), "the codec panic must propagate");
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(
        names(&directory),
        ["model.safetensors"],
        "temporary removed"
    );

    // The destination is reusable afterwards.
    save_archive(&path, &borrowed(&tensors), &ArchiveOptions::default()).unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(names(&directory), ["model.safetensors"]);

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn application_checkpoint_manifest_is_readable_before_payloads_and_resume_uses_checked_copy() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    // Typed integer state is preserved exactly beside float parameters.
    let weights = Tensor::from_iter((0..64).map(|index| index as f32 * 0.5), &[8, 8]).unwrap();
    let step = Tensor::from_slice(&[9_007_199_254_740_993i64]).unwrap();
    let rng = Tensor::from_slice(&[u64::MAX, 0x0123_4567_89ab_cdef]).unwrap();

    let mut fields = train_station::io::ApplicationFields::new();
    fields
        .insert("app.manifest", r#"{"version":1,"kind":"resume","boundary":"after-update","tensors":["weights","step","rng"]}"#)
        .unwrap();

    let options = ArchiveOptions::default()
        .with_application(fields)
        .with_digests(true);

    let directory = scratch("checkpoint");
    let path = directory.join("resume.safetensors");
    save_archive(
        &path,
        &[("weights", &weights), ("step", &step), ("rng", &rng)],
        &options,
    )
    .unwrap();

    let mut archive = Archive::open_file(&path, Limits::default()).unwrap();
    let manifest = archive
        .metadata()
        .application()
        .get("app.manifest")
        .unwrap()
        .to_owned();

    assert!(manifest.contains("after-update"));
    let model_names: Vec<&str> = archive.entries().iter().map(|entry| entry.name()).collect();
    assert_eq!(model_names.len(), 3);

    let mut loaded = archive.load(&["weights", "step", "rng"], &context).unwrap();
    assert_eq!(
        loaded[1].1.to_vec::<i64>().unwrap(),
        [9_007_199_254_740_993]
    );
    assert_eq!(
        loaded[2].1.to_vec::<u64>().unwrap(),
        [u64::MAX, 0x0123_4567_89ab_cdef]
    );

    // Resume validates the full requested set first, then uses the existing checked `copy_`.
    let mut target = Tensor::from_iter((0..64).map(|_| 0.0f32), &[8, 8]).unwrap();
    target.copy_(&loaded.remove(0).1).unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        weights.to_vec::<f32>().unwrap()
    );

    let mut wrong = Tensor::from_iter((0..32).map(|_| 0.0f32), &[4, 8]).unwrap();
    let before = wrong.to_vec::<f32>().unwrap();
    let again = archive
        .load(&["weights"], &context)
        .unwrap()
        .pop()
        .unwrap()
        .1;

    assert!(wrong.copy_(&again).is_err());
    assert_eq!(
        wrong.to_vec::<f32>().unwrap(),
        before,
        "a refused copy leaves the model untouched"
    );

    fs::remove_dir_all(&directory).unwrap();
}
