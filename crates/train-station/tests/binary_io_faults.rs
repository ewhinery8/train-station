#![cfg(feature = "io")]

//! Faulting and changing inputs of binary archives: short, interrupted, failing and early-ending
//! readers and a reader reused over a changing file.
mod binary_support;
use std::cell::RefCell;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::rc::Rc;

use train_station::default_runtime;
use train_station::io::{Archive, ArchiveOptions, IoErrorKind, Limits, LoadContext, write_archive};

use binary_support::sample::sample;
use binary_support::{borrowed, table_tensors, wire_of};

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

#[test]
fn short_interrupted_and_failing_reads_never_publish_a_partial_batch() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    let tensors = table_tensors(&[
        binary_support::PORTABLE[0],
        binary_support::PORTABLE[9],
        binary_support::WIDE[0],
    ]);

    let mut bytes = Vec::new();
    write_archive(
        &mut bytes,
        &borrowed(&tensors),
        &ArchiveOptions::default().with_digests(true),
    )
    .unwrap();

    let mut trickled = Archive::open(
        Trickle(Cursor::new(bytes.clone()), false),
        Limits::default(),
    )
    .unwrap();
    let loaded = trickled.load_all(&context).unwrap();
    assert_eq!(loaded.len(), 3);

    for (name, tensor) in &loaded {
        let want = tensors.iter().find(|(known, _)| known == name).unwrap();
        assert_eq!(wire_of(tensor), wire_of(&want.1));
    }

    let live = runtime.memory_stats().requested_live_bytes();
    for budget in 0..bytes.len() {
        let outcome = Archive::open(
            Failing(Cursor::new(bytes.clone()), budget),
            Limits::default(),
        )
        .and_then(|mut archive| archive.load_all(&context));
        let error = outcome
            .err()
            .unwrap_or_else(|| panic!("fault at {budget} not observed"));

        assert_eq!(error.kind(), IoErrorKind::Io, "budget {budget}");
        assert!(std::error::Error::source(&error).is_some());
    }

    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
}

/// Reports end of input after `budget` bytes while `seek` still reports the original length.
struct Cut<T>(T, usize);
impl<T: Read> Read for Cut<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let limit = buffer.len().min(self.1);
        let count = self.0.read(&mut buffer[..limit])?;
        self.1 -= count;
        Ok(count)
    }
}

impl<T: Seek> Seek for Cut<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

#[test]
fn input_that_ends_early_after_the_extent_was_measured_is_an_integrity_error() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let bytes = sample(true);
    let live = runtime.memory_stats().requested_live_bytes();

    for budget in (0..bytes.len()).step_by(997).chain([bytes.len() - 1]) {
        let outcome = Archive::open(Cut(Cursor::new(bytes.clone()), budget), Limits::default())
            .and_then(|mut archive| archive.load_all(&context));
        let error = outcome
            .err()
            .unwrap_or_else(|| panic!("cut at {budget} not observed"));

        assert_eq!(error.kind(), IoErrorKind::Integrity, "budget {budget}");
    }

    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
}

/// A handle to bytes the test can change after the archive was opened.
struct Shared(Rc<RefCell<Vec<u8>>>, u64);
impl Read for Shared {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let data = self.0.borrow();
        let start = usize::try_from(self.1).unwrap().min(data.len());
        let count = buffer.len().min(data.len() - start);
        buffer[..count].copy_from_slice(&data[start..start + count]);
        self.1 += count as u64;
        Ok(count)
    }
}

impl Seek for Shared {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        let length = self.0.borrow().len() as i64;
        let next = match position {
            SeekFrom::Start(offset) => offset as i64,
            SeekFrom::End(delta) => length + delta,
            SeekFrom::Current(delta) => self.1 as i64 + delta,
        };
        self.1 = u64::try_from(next).map_err(|_| io::Error::other("negative seek"))?;
        Ok(self.1)
    }
}

#[test]
fn a_reader_reused_over_a_changing_file_stays_checked() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    for digests in [false, true] {
        let good = sample(digests);

        let open = |bytes: &[u8]| {
            let shared = Rc::new(RefCell::new(bytes.to_vec()));
            let archive = Archive::open(Shared(Rc::clone(&shared), 0), Limits::default()).unwrap();
            (archive, shared)
        };

        // Truncation, growth: the extent measured at open no longer holds.
        let (mut archive, shared) = open(&good);
        shared.borrow_mut().truncate(good.len() - 1);
        assert_eq!(
            archive.load(&["w1"], &context).err().unwrap().kind(),
            IoErrorKind::Integrity
        );

        let (mut archive, shared) = open(&good);
        shared.borrow_mut().push(0);
        assert_eq!(
            archive.load(&["w1"], &context).err().unwrap().kind(),
            IoErrorKind::Integrity
        );
        shared.borrow_mut().clear();
        assert_eq!(
            archive.load(&["w1"], &context).err().unwrap().kind(),
            IoErrorKind::Integrity
        );

        // Same extent, changed payload: caught exactly when a digest is declared.
        let (mut archive, shared) = open(&good);
        let last = good.len() - 1;
        shared.borrow_mut()[last] ^= 0xff;

        let outcome = archive.load(&["wide"], &context);
        match digests {
            true => assert_eq!(outcome.err().unwrap().kind(), IoErrorKind::Integrity),
            false => assert!(
                outcome.is_ok(),
                "no declared digest: value change is undetectable"
            ),
        }

        // A different valid archive of the same extent never reads outside the checked ranges.
        let (mut archive, shared) = open(&good);
        let mut swapped = good.clone();
        swapped.reverse();
        *shared.borrow_mut() = swapped;
        let _ = archive.load_all(&context);
    }
}
