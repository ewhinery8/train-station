//! Archive reader: bounded header inspection with complete structural validation, then
//! selected payload ranges decoded through the crate's codec load sessions.
mod metadata;
mod options;

pub use crate::io::binary::read::metadata::{Encoding, EntryMetadata, ExtendedEncoding};
pub use crate::io::binary::read::options::ArchiveReadOptions;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::Tensor;
use crate::io::binary::digest::{DIGEST_BYTES, Meter};
use crate::io::binary::header::{LENGTH_BYTES, MAX_HEADER_BYTES, RawHeader, parse};
use crate::io::binary::profile::ArchiveMetadata;
use crate::io::binary::read::metadata::{bind, metadata, resolve, rows};
use crate::io::limits::limit;
use crate::io::{CodecRegistration, IoError, IoErrorKind, Limits, LoadContext};

/// An opened archive. Opening reads only the length prefix and the bounded header; every load
/// seeks to and reads exactly the selected ranges. Neither a path nor a seekable reader implies
/// an immutable file: each load rechecks the extent and every range read.
pub struct Archive<R> {
    reader: R,
    payload_start: u64,
    /// Absolute end of the archive measured at open.
    end: u64,
    extent: usize,
    header_bytes: usize,
    max_name_bytes: usize,
    header_depth: usize,
    limits: Limits,
    require_digests: bool,
    entries: Vec<EntryMetadata>,
    /// Entry positions sorted by name.
    order: Vec<u32>,
    metadata: ArchiveMetadata,
}

/// An early end of input after the extent was measured means the source changed or is cut.
fn truncation(error: IoError) -> IoError {
    let cut = error.kind() == IoErrorKind::Io
        && std::error::Error::source(&error)
            .and_then(|source| source.downcast_ref::<io::Error>())
            .is_some_and(|source| source.kind() == io::ErrorKind::UnexpectedEof);
    if cut {
        IoError::new(
            IoErrorKind::Integrity,
            "archive ended before a declared range: truncated or changed after inspection",
        )
    } else {
        error
    }
}

impl<R: Read + Seek> Archive<R> {
    /// Opens with `limits` and default strictness.
    pub fn open(reader: R, limits: Limits) -> Result<Self, IoError> {
        Self::open_with(reader, &ArchiveReadOptions::new(limits))
    }

    /// Reads the archive starting at the reader's current position through its end, validating
    /// the header, profile, ranges and digest declarations; no payload byte is read.
    pub fn open_with(mut reader: R, options: &ArchiveReadOptions) -> Result<Self, IoError> {
        let limits = options.limits();
        let base = reader.stream_position()?;
        let end = reader.seek(SeekFrom::End(0))?;

        let extent = end
            .checked_sub(base)
            .ok_or_else(|| IoError::malformed("reader is positioned beyond the end"))?;

        let admitted =
            usize::try_from(extent).map_err(|_| limit("archive extent exceeds policy"))?;
        limits.check_document(admitted, (0, 0))?;
        if admitted < LENGTH_BYTES {
            return Err(IoError::malformed(
                "archive is shorter than the header length",
            ));
        }

        reader.seek(SeekFrom::Start(base))?;
        let mut prefix = [0u8; LENGTH_BYTES];
        reader
            .read_exact(&mut prefix)
            .map_err(IoError::from)
            .map_err(truncation)?;

        let declared = u64::from_le_bytes(prefix);
        if declared > MAX_HEADER_BYTES as u64 {
            return Err(limit("header exceeds the safetensors format maximum"));
        }

        let header_bytes = declared as usize;
        limits.check_document(admitted, (header_bytes, 0))?;
        if header_bytes > admitted - LENGTH_BYTES {
            return Err(IoError::malformed("header length exceeds the archive"));
        }

        let mut text = vec![0u8; header_bytes];
        reader
            .read_exact(&mut text)
            .map_err(IoError::from)
            .map_err(truncation)?;

        let header = parse(&text, &limits)?;
        drop(text);
        let payload = admitted - LENGTH_BYTES - header_bytes;

        let RawHeader {
            metadata: fields,
            tensors,
        } = header;

        // The validated grammar contains only root, metadata/tensor objects and row arrays.
        // JSON encoded inside metadata strings does not add header containers.
        let header_depth = if !tensors.is_empty() {
            3
        } else if fields.is_some() {
            2
        } else {
            1
        };
        limits.check_depth(header_depth)?;

        let max_name_bytes = tensors
            .iter()
            .map(|tensor| tensor.name.len())
            .chain(fields.iter().flatten().map(|(key, _)| key.len()))
            .max()
            .unwrap_or(0);

        let parsed = metadata(fields, &limits)?;
        if !options.profile_requirement().admits(parsed.profile) {
            return Err(IoError::malformed(
                "archive profile does not satisfy the reader's requirement",
            ));
        }

        let (entries, order) = bind(rows(tensors, (&limits, payload))?, &parsed, &limits)?;

        let mut archive = Self {
            reader,
            payload_start: base + (LENGTH_BYTES + header_bytes) as u64,
            end,
            extent: admitted,
            header_bytes,
            max_name_bytes,
            header_depth,
            limits,
            require_digests: options.digests_required(),
            entries,
            order,
            metadata: ArchiveMetadata::new(parsed.application, parsed.profile, Vec::new()),
        };

        archive.declare(parsed.digests)?;
        Ok(archive)
    }

    /// Attaches structurally validated digest declarations; each must name an entry.
    fn declare(&mut self, digests: Vec<(String, [u8; DIGEST_BYTES])>) -> Result<(), IoError> {
        for (name, digest) in &digests {
            let position = self.position(name).ok_or_else(|| {
                IoError::malformed("digest declared for a tensor that does not exist")
            })?;
            self.entries[position].digest = Some(*digest);
        }

        let application = self.metadata.application().clone();
        self.metadata = ArchiveMetadata::new(application, self.metadata.profile(), digests);
        Ok(())
    }

    /// Entries in payload order.
    #[inline]
    pub fn entries(&self) -> &[EntryMetadata] {
        &self.entries
    }

    #[inline]
    /// Archive metadata available without reading payloads.
    pub const fn metadata(&self) -> &ArchiveMetadata {
        &self.metadata
    }

    /// Looks up an entry by its exact name without reading its payload.
    pub fn entry(&self, name: &str) -> Option<&EntryMetadata> {
        self.position(name).map(|position| &self.entries[position])
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.order
            .binary_search_by(|&index| self.entries[index as usize].name().cmp(name))
            .ok()
            .map(|position| self.order[position] as usize)
    }

    /// Loads exactly `names`, in that order. Repeated or missing names fail before any read or
    /// allocation, the aggregate decoded budget is checked before the first payload byte, and
    /// the batch is returned only if every Tensor is complete and every declared digest holds.
    pub fn load(
        &mut self,
        names: &[&str],
        context: &LoadContext<'_>,
    ) -> Result<Vec<(String, Tensor)>, IoError> {
        self.check_selection(names.len(), context)?;

        let mut selected = Vec::with_capacity(names.len());
        for name in names {
            selected.push(
                self.position(name)
                    .ok_or_else(|| IoError::malformed("requested entry is not in the archive"))?,
            );
        }

        let mut sorted = selected.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(IoError::malformed("entry selected more than once"));
        }

        self.load_selected(&selected, context)
    }

    /// Loads and verifies every entry, in payload order.
    pub fn load_all(
        &mut self,
        context: &LoadContext<'_>,
    ) -> Result<Vec<(String, Tensor)>, IoError> {
        self.check_selection(self.entries.len(), context)?;
        let selected: Vec<usize> = (0..self.entries.len()).collect();
        self.load_selected(&selected, context)
    }

    fn check_selection(&self, count: usize, context: &LoadContext<'_>) -> Result<(), IoError> {
        if count > self.limits.intersection(context.limits()).spec().entries {
            return Err(limit("selected entry count exceeds policy"));
        }
        Ok(())
    }

    fn load_selected(
        &mut self,
        selected: &[usize],
        context: &LoadContext<'_>,
    ) -> Result<Vec<(String, Tensor)>, IoError> {
        let limits = self.limits.intersection(context.limits());
        limits.check_document(self.extent, (self.header_bytes, self.entries.len()))?;
        if self.max_name_bytes > limits.spec().name_bytes {
            return Err(limit("decoded name exceeds policy"));
        }
        limits.check_depth(self.header_depth)?;

        let registrations = self.preflight(selected, (context, &limits))?;

        if self.reader.seek(SeekFrom::End(0))? != self.end {
            return Err(IoError::new(
                IoErrorKind::Integrity,
                "archive extent changed after inspection",
            ));
        }

        let mut session = context.session(self.limits);
        let mut loaded = Vec::with_capacity(selected.len());
        for (&index, registration) in selected.iter().zip(registrations) {
            let entry = &self.entries[index];
            let length = entry.wire_bytes();

            self.reader
                .seek(SeekFrom::Start(self.payload_start + entry.range.0 as u64))?;

            let mut meter = Meter::new(&mut self.reader, (length, entry.digest.is_some()));
            let (tensor, _) = session
                .load((registration, &entry.shape), (&mut meter, length))
                .map_err(truncation)?;

            if let (Some(expected), Some(actual)) = (entry.digest, meter.digest())
                && expected != actual
            {
                return Err(IoError::new(
                    IoErrorKind::Integrity,
                    format!("SHA-256 digest mismatch for entry `{}`", entry.name),
                ));
            }

            loaded.push((entry.name.to_string(), tensor));
        }

        Ok(loaded)
    }

    /// Codec resolution, digest policy and the aggregate decoded budget, before any read.
    fn preflight<'c>(
        &self,
        selected: &[usize],
        (context, limits): (&LoadContext<'c>, &Limits),
    ) -> Result<Vec<&'c CodecRegistration>, IoError> {
        let mut native = 0usize;
        let mut registrations = Vec::with_capacity(selected.len());

        for &index in selected {
            let entry = &self.entries[index];
            let registration = resolve(context.registry(), entry)?;

            if self.require_digests && entry.digest.is_none() {
                return Err(IoError::new(
                    IoErrorKind::Integrity,
                    "a digest is required but the selected entry declares none",
                ));
            }

            let extent = limits.tensor_extent(
                &entry.shape,
                (registration.dtype(), registration.identity().wire_width),
            )?;

            native = native
                .checked_add(extent.native_bytes())
                .filter(|&total| total <= limits.spec().selected_bytes)
                .ok_or_else(|| limit("selected native allocation exceeds policy"))?;

            registrations.push(registration);
        }

        Ok(registrations)
    }
}

impl Archive<File> {
    /// Opens a file; the file handle is the reader.
    pub fn open_file(path: impl AsRef<Path>, limits: Limits) -> Result<Self, IoError> {
        Self::open(File::open(path)?, limits)
    }
}

/// The single-tensor convention: exactly one entry, named `tensor`.
use crate::io::binary::SINGLE_TENSOR_NAME as SINGLE_NAME;

pub(in crate::io) fn read_single<R: Read + Seek>(
    reader: R,
    context: &LoadContext<'_>,
) -> Result<Tensor, IoError> {
    let mut archive = Archive::open(reader, context.limits())?;

    if !matches!(archive.entries(), [only] if only.name() == SINGLE_NAME) {
        return Err(IoError::malformed(
            "a single-tensor archive has exactly one entry named `tensor`",
        ));
    }

    let (_, tensor) = archive
        .load(&[SINGLE_NAME], context)?
        .pop()
        .expect("a successful load of one name returns one tensor");
    Ok(tensor)
}
