#![cfg(feature = "io")]

//! Readers, writers, files and two-pass revalidation through the one implementation.
mod binary_support;
use std::fs;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use train_station::io::{
    Durability, IoErrorKind, JsonFormat, JsonOptions, Limits, LimitsSpec, LoadContext, WriteOptions,
};
use train_station::{C128, Tensor, default_runtime};

use binary_support::{names, scratch};

fn source() -> Tensor {
    Tensor::from_slice(&[1.5f32, -0.0, 1e-7, f32::NAN, 3.0]).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// One byte per call, with an Interrupted result before every successful one.
struct Trickle<T>(T, bool);
impl<T: Read> Read for Trickle<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.1 = !self.1;
        if self.1 {
            return Err(io::ErrorKind::Interrupted.into());
        }

        let limit = buffer.len().min(1);
        self.0.read(&mut buffer[..limit])
    }
}

impl<T: Seek> Seek for Trickle<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

/// Fails every read after `budget` bytes.
struct Failing<T>(T, usize);
impl<T: Read> Read for Failing<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.1 == 0 {
            return Err(io::Error::other("injected read fault"));
        }

        let limit = buffer.len().min(self.1);
        let count = self.0.read(&mut buffer[..limit])?;
        self.1 -= count;
        Ok(count)
    }
}

impl<T: Seek> Seek for Failing<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

/// Serves the first document until the second `SeekFrom::Start`, then the replacement.
struct Switching {
    documents: [Vec<u8>; 2],
    starts: usize,
    cursor: Cursor<Vec<u8>>,
}

impl Switching {
    fn new(first: &str, second: &str) -> Self {
        Self {
            documents: [first.into(), second.into()],
            starts: 0,
            cursor: Cursor::new(first.into()),
        }
    }
}

impl Read for Switching {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.cursor.read(buffer)
    }
}

impl Seek for Switching {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        if let SeekFrom::Start(_) = position {
            self.starts += 1;
            if self.starts == 2 {
                self.cursor = Cursor::new(self.documents[1].clone());
            }
        }

        self.cursor.seek(position)
    }
}

#[test]
fn strings_bytes_readers_and_files_share_one_implementation() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let tensor = source();
    let text = tensor.to_json().unwrap();
    let want = bits(&tensor);

    assert_eq!(bits(&Tensor::from_json(&text, &context).unwrap()), want);
    assert_eq!(
        bits(&Tensor::from_json_bytes(text.as_bytes(), &context).unwrap()),
        want
    );
    assert_eq!(
        bits(&Tensor::read_json(Cursor::new(text.clone()), &context).unwrap()),
        want
    );
    assert_eq!(
        bits(&Tensor::read_json(Trickle(Cursor::new(text.clone()), false), &context).unwrap()),
        want
    );

    let directory = scratch("files");
    let path = directory.join("tensor.json");

    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let options = JsonOptions::default()
            .with_format(format)
            .with_durability(Durability::Sync);

        tensor.save_json_with(&path, &options).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            tensor.to_json_with(&options).unwrap()
        );
        assert_eq!(
            bits(&Tensor::load_json_with(&path, &context).unwrap()),
            want
        );
        let (loaded, metadata) = Tensor::load_json_with_metadata(&path, &context).unwrap();
        assert_eq!((bits(&loaded), metadata.name()), (want.clone(), None));
    }

    assert_eq!(names(&directory), ["tensor.json"], "no temporary left");
    assert_eq!(
        Tensor::from_json_bytes(&[0xff, 0xfe], &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );
    assert_eq!(
        Tensor::load_json_with(directory.join("missing.json"), &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Io
    );

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn nonzero_start_defines_the_document_extent_and_trailing_content_fails() {
    let runtime = default_runtime().unwrap();
    let tensor = source();
    let text = tensor.to_json().unwrap();
    let prefix = b"HEADER-NOT-JSON\n";
    let mut bytes = prefix.to_vec();
    bytes.extend_from_slice(text.as_bytes());
    let mut cursor = Cursor::new(bytes.clone());
    cursor.set_position(prefix.len() as u64);

    // The prefix is outside the document and outside the encoded-input bound.
    let exact = Limits::try_new(LimitsSpec {
        encoded_bytes: text.len(),
        ..LimitsSpec::default()
    })
    .unwrap();
    let context = LoadContext::new(&runtime).with_limits(exact);

    assert_eq!(
        bits(&Tensor::read_json(cursor, &context).unwrap()),
        bits(&tensor)
    );

    let short = Limits::try_new(LimitsSpec {
        encoded_bytes: text.len() - 1,
        ..LimitsSpec::default()
    })
    .unwrap();
    let mut cursor = Cursor::new(bytes.clone());
    cursor.set_position(prefix.len() as u64);

    assert_eq!(
        Tensor::read_json(cursor, &LoadContext::new(&runtime).with_limits(short))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );

    // Position zero sees the prefix as malformed content; content after the object is trailing.
    let context = LoadContext::new(&runtime);
    assert_eq!(
        Tensor::read_json(Cursor::new(bytes.clone()), &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );

    bytes.extend_from_slice(b"\nSECOND");
    let mut cursor = Cursor::new(bytes);
    cursor.set_position(prefix.len() as u64);
    assert_eq!(
        Tensor::read_json(cursor, &context).err().unwrap().kind(),
        IoErrorKind::MalformedData
    );

    let mut beyond = Cursor::new(text.clone().into_bytes());
    beyond.set_position(text.len() as u64 + 10);
    assert_eq!(
        Tensor::read_json(beyond, &context).err().unwrap().kind(),
        IoErrorKind::MalformedData
    );
}

#[test]
fn injected_read_faults_at_every_offset_report_io_without_a_tensor() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let text = Tensor::from_slice(&[1i8, 2]).unwrap().to_json().unwrap();
    let live = runtime.memory_stats().requested_live_bytes();

    // Faults in the first pass (offsets below the length) and in the second (at and above).
    for budget in 0..2 * text.len() {
        let error = Tensor::read_json(Failing(Cursor::new(text.clone()), budget), &context).err();
        let error = error.unwrap_or_else(|| panic!("fault at {budget} was not observed"));
        assert_eq!(error.kind(), IoErrorKind::Io, "budget {budget}");
        assert!(std::error::Error::source(&error).is_some());
    }

    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
}

#[test]
fn a_document_that_changes_between_passes_is_rejected_at_the_changed_field() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let core = r#"{"format":"train-station.tensor","version":1,"dtype":"i8","shape":[2],"encoding":"values","data":[1,2]}"#;

    // Pass two is bounded by the preflight extent, so changed documents are padded to it.
    let extent = core.len() + 120;
    let pad = |text: &str| format!("{text:<extent$}");
    let base = pad(core);
    let swap = |from: &str, to: &str| pad(&core.replacen(from, to, 1));
    let (integrity, malformed) = (IoErrorKind::Integrity, IoErrorKind::MalformedData);

    let variants = [
        (swap("\"i8\"", "\"u8\""), integrity),
        (swap("\"i8\"", "\"f32\""), integrity),
        (swap("[2]", "[1,2]"), integrity),
        (
            swap(
                "\"shape\":[2],",
                "\"shape\":[2],\"metadata\":{\"name\":\"x\"},",
            ),
            integrity,
        ),
        (swap("[1,2]", "[1,2,3]"), integrity),
        (swap("[1,2]", "[1]"), integrity),
        (swap("[1,2]", "[]"), integrity),
        (swap("[1,2]", "[1,300]"), malformed),
        (
            swap(
                "\"data\":[1,2]",
                "\"data\":[1,2],\"metadata\":{\"tags\":[\"t\"]}",
            ),
            integrity,
        ),
        (swap("\"values\"", "\"hex\""), integrity),
        (swap("\"data\":[1,2]", "\"data\":[1,2],\"x\":1"), malformed),
        (pad(&core.replacen('}', " ", 1)), malformed),
        (pad(""), malformed),
    ];

    for (changed, kind) in &variants {
        let error = Tensor::read_json(Switching::new(&base, changed), &context).err();
        let error = error.unwrap_or_else(|| panic!("accepted change to {changed}"));
        assert_eq!(error.kind(), *kind, "{changed}: {error}");
    }

    assert!(Tensor::read_json(Switching::new(&base, &base), &context).is_ok());

    // A pass-two document that grew is read only through the admitted extent.
    let grown = format!("{base}garbage");
    assert!(Tensor::read_json(Switching::new(&base, &grown), &context).is_ok());

    // A shorter valid pass-two document is read to its own end.
    let shorter = core.to_owned();
    assert_eq!(
        Tensor::read_json(Switching::new(&base, &shorter), &context)
            .unwrap()
            .to_vec::<i8>()
            .unwrap(),
        [1, 2]
    );
}

struct Chunky<'a>(&'a mut Vec<u8>, usize);
impl Write for Chunky<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.1 += 1;
        if self.1.is_multiple_of(3) {
            return Err(io::ErrorKind::Interrupted.into());
        }

        let count = bytes.len().min(2);
        self.0.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailAfter(usize, usize);
impl Write for FailAfter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0 == 0 {
            return Err(io::Error::other("injected write fault"));
        }

        let count = bytes.len().min(self.0);
        self.0 -= count;
        self.1 += count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.0 == 0 {
            Err(io::Error::other("injected flush fault"))
        } else {
            Ok(())
        }
    }
}

struct Zero;
impl Write for Zero {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Ok(0)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn short_interrupted_and_failing_writers_are_handled_and_reported() {
    let tensor = source();
    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let options = JsonOptions::default().with_format(format);
        let expected = tensor.to_json_with(&options).unwrap();
        let mut sink = Vec::new();
        tensor.write_json(Chunky(&mut sink, 0), &options).unwrap();

        assert_eq!(sink, expected.as_bytes());

        // Every cut point, including a fault only at the final flush, is an Io error.
        for allowed in 0..=expected.len() {
            let error = tensor.write_json(FailAfter(allowed, 0), &options).err();
            let error = error.unwrap_or_else(|| panic!("fault after {allowed} bytes lost"));
            assert_eq!(error.kind(), IoErrorKind::Io, "{allowed}");
        }

        assert_eq!(
            tensor.write_json(Zero, &options).err().unwrap().kind(),
            IoErrorKind::Io
        );

        // Codec chunks that split elements (5, 7 and 13 bytes against 4, 8 and 16 byte elements).
        let split = |chunk_bytes| {
            let limits = Limits::try_new(LimitsSpec {
                chunk_bytes,
                ..LimitsSpec::default()
            })
            .unwrap();
            options
                .clone()
                .with_write_options(WriteOptions::new(limits))
        };

        for odd in [5, 7, 13] {
            assert_eq!(
                tensor.to_json_with(&split(odd)).unwrap(),
                expected,
                "f32 chunk {odd}"
            );
        }

        let wide = Tensor::from_slice(&[C128::new(1.5, -2.0), C128::new(f64::NAN, 0.1)]).unwrap();
        assert_eq!(
            wide.to_json_with(&split(17)).unwrap(),
            wide.to_json_with(&options).unwrap()
        );

        let sums = Tensor::from_slice(&[u128::MAX, 1]).unwrap();
        assert_eq!(
            sums.to_json_with(&split(17)).unwrap(),
            sums.to_json_with(&options).unwrap()
        );
    }

    assert_eq!(
        bits(&tensor),
        bits(&source()),
        "source tensor is unchanged by failed writes"
    );
}

#[test]
fn failed_saves_preserve_the_old_file_and_remove_the_temporary() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let directory = scratch("atomic");
    let path = directory.join("model.json");
    let options = JsonOptions::default();

    source().save_json_with(&path, &options).unwrap();
    let old = fs::read(&path).unwrap();

    // Device-free precommit failures: a limit rejection before any byte, and a replacement
    // target that is a directory (rename refuses it).
    let one = Tensor::from_slice(&[9.0f32; 4]).unwrap();
    let tight = Limits::try_new(LimitsSpec {
        rank: 0,
        ..LimitsSpec::default()
    })
    .unwrap();
    let rejected =
        JsonOptions::default().with_write_options(train_station::io::WriteOptions::new(tight));

    assert_eq!(
        one.reshape(&[2, 2])
            .unwrap()
            .save_json_with(&path, &rejected)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );

    assert_eq!(fs::read(&path).unwrap(), old);
    assert_eq!(names(&directory), ["model.json"]);

    let occupied = directory.join("occupied");
    fs::create_dir(&occupied).unwrap();
    fs::write(occupied.join("keep"), b"keep").unwrap();
    let error = one.save_json_with(&occupied, &options).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::FileCommit);
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(fs::read(occupied.join("keep")).unwrap(), b"keep");

    assert_eq!(
        names(&directory),
        ["model.json", "occupied"],
        "temporary removed"
    );

    assert_eq!(
        one.save_json_with(directory.join("missing/x.json"), &options)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Io
    );

    assert_eq!(
        one.save_json_with(Path::new("/"), &options)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Io
    );

    // Success replaces atomically and the old bytes were never partially visible.
    one.save_json_with(&path, &options).unwrap();
    assert_eq!(
        bits(&Tensor::load_json_with(&path, &context).unwrap()),
        bits(&one)
    );
    assert_eq!(names(&directory), ["model.json", "occupied"]);

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn paths_with_spaces_unicode_and_long_names_save_and_load_without_a_leftover() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let root = scratch("paths");
    let tensor = source();
    let want = bits(&tensor);

    // A multi-byte name just under the 255-byte component limit common to ext4, NTFS (in UTF-16
    // units) and APFS: the temporary sibling must not push a legal destination name over it.
    let long = format!("{}.json", "é".repeat(120));
    for (directory, name) in [
        ("with space", "model v1.json"),
        ("naïve-模型-🚂", "tensor ✓ 数据.json"),
        ("dots.and..more", ".leading-dot.json"),
        ("plain", long.as_str()),
    ] {
        let directory = root.join(directory);
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join(name);

        for durability in [Durability::Flush, Durability::Sync] {
            let options = JsonOptions::default().with_durability(durability);
            tensor.save_json_with(&path, &options).unwrap();
            assert_eq!(
                bits(&Tensor::load_json_with(&path, &context).unwrap()),
                want
            );
        }

        assert_eq!(names(&directory), [name], "no temporary left in {name}");
    }

    fs::remove_dir_all(&root).unwrap();
}
