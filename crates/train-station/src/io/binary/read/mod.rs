//! Archive reader: validates the whole header on open, then decodes only the selected payload
//! ranges.
mod metadata;

pub use crate::io::binary::read::metadata::{Encoding, EntryMetadata, ExtendedEncoding};

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::Tensor;
use crate::io::binary::digest::{DIGEST_BYTES, Meter};
use crate::io::binary::header::{LENGTH_BYTES, MAX_HEADER_BYTES, RawHeader, parse};
use crate::io::binary::profile::{ArchiveMetadata, ProfileRequirement};
use crate::io::binary::read::metadata::{bind, metadata, resolve, rows};
use crate::io::limits::{OVERFLOW, check, exceeded};
use crate::io::{CodecRegistration, IoError, IoErrorKind, Limits, LoadContext};

/// An opened safetensors-framed archive (`safetensors.safe_open`).
///
/// Opening reads and validates only the header, so entry names, dtypes, shapes, declared digests
/// and saved `requires_grad` flags are available without reading any payload. Loading seeks to
/// and reads exactly the selected entries. Neither a path nor a seekable reader implies an
/// immutable file: each load rechecks the archive's extent and every range it reads.
///
/// [`Archive::open_file`] uses the default read limits. For control, open with a
/// [`LoadContext`] through [`Archive::open_file_with`] and load with the same context: each call
/// checks the limits and profile requirement of the context it is given.
/// [`load_named`](crate::io::load_named) opens and loads every entry in one call.
///
/// The format is specified in docs/file-formats.md in the repository.
///
/// # Examples
///
/// ```
/// use train_station::io::{Archive, LoadContext, save_named};
/// use train_station::{BuiltinCpuProvider, Runtime, Tensor};
///
/// let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
/// let weight = runtime.enter(|| Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true))?;
/// let bias = runtime.enter(|| Tensor::from_slice(&[0.5_f32]))?;
/// let path = std::env::temp_dir().join("train_station_archive_doc.safetensors");
///
/// save_named(&path, [("weight", &weight), ("bias", &bias)])?;
/// let mut archive = Archive::open_file(&path)?;
/// assert_eq!(archive.entries().len(), 2);
/// assert!(archive.entry("weight").unwrap().requires_grad());
///
/// let loaded = archive.load(&["weight"], &LoadContext::new(&runtime))?;
/// assert_eq!(loaded[0].0, "weight");
/// assert_eq!(loaded[0].1.to_vec::<f32>()?, [1.0, 2.0]);
/// assert!(loaded[0].1.tracks_grad() && loaded[0].1.is_leaf());
/// std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Archive<R> {
    reader: R,
    payload_start: u64,
    /// Absolute end of the archive measured at open.
    end: u64,
    extent: usize,
    header_bytes: usize,
    max_name_bytes: usize,
    header_depth: usize,
    entries: Vec<EntryMetadata>,
    /// Entry positions sorted by name.
    order: Vec<u32>,
    metadata: ArchiveMetadata,
}

fn not_differentiable(entry: &EntryMetadata) -> IoError {
    IoError::malformed(format!(
        "entry `{}` requires gradients but its dtype `{}` cannot",
        entry.name,
        entry.dtype_name()
    ))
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
    /// Opens an archive from a seekable reader with the default read limits, accepting either
    /// profile.
    ///
    /// # Errors
    /// The errors of [`Archive::open_with`].
    pub fn open(reader: R) -> Result<Self, IoError> {
        Self::open_within(reader, (Limits::default(), ProfileRequirement::Any))
    }

    /// Opens an archive that runs from the reader's current position to its end, validating the
    /// header, profile, payload ranges and digest declarations against `context`'s limits and
    /// [`LoadContext::profile_requirement`]. No payload byte is read; every payload range must
    /// lie within the archive's measured length, so a load never allocates for bytes the source
    /// does not hold.
    ///
    /// # Errors
    /// - [`IoErrorKind::Io`] if reading or seeking fails.
    /// - [`IoErrorKind::MalformedData`] if the archive is shorter than its header length, the
    ///   header is invalid, names repeat, ranges are inconsistent, profile metadata, digest or
    ///   `requires_grad` declarations are inconsistent, a built-in entry that cannot require
    ///   gradients is declared to, or the profile does not satisfy
    ///   [`LoadContext::with_required_profile`].
    /// - [`IoErrorKind::UnsupportedVersion`] for a profile or manifest version this crate does
    ///   not read.
    /// - [`IoErrorKind::UnsupportedCodec`] for a safetensors dtype code that is not recognized.
    /// - [`IoErrorKind::Limit`] if the archive exceeds the context's limits.
    /// - [`IoErrorKind::Integrity`] if the reader ends earlier than the size measured when
    ///   opening began.
    pub fn open_with(reader: R, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::open_within(reader, (context.limits(), context.profile_requirement()))
    }

    fn open_within(
        mut reader: R,
        (limits, profile): (Limits, ProfileRequirement),
    ) -> Result<Self, IoError> {
        let base = reader.stream_position()?;
        let end = reader.seek(SeekFrom::End(0))?;

        let extent = end
            .checked_sub(base)
            .ok_or_else(|| IoError::malformed("reader is positioned beyond the end"))?;

        let admitted = usize::try_from(extent)
            .map_err(|_| exceeded("encoded_bytes", limits.spec().encoded_bytes, extent))?;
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
            return Err(exceeded(
                "safetensors header_bytes",
                MAX_HEADER_BYTES,
                declared,
            ));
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
        check_profile(profile, parsed.profile)?;

        let (entries, order) = bind(rows(tensors, (&limits, payload))?, &parsed, &limits)?;

        let mut archive = Self {
            reader,
            payload_start: base + (LENGTH_BYTES + header_bytes) as u64,
            end,
            extent: admitted,
            header_bytes,
            max_name_bytes,
            header_depth,
            entries,
            order,
            metadata: ArchiveMetadata::new(parsed.application, parsed.profile, Vec::new()),
        };

        archive.declare(parsed.digests)?;
        archive.mark(&parsed.requires_grad)?;
        Ok(archive)
    }

    /// Attaches the `requires_grad` declarations; each must name an entry whose dtype, when the
    /// header alone determines it, can require gradients.
    fn mark(&mut self, names: &[String]) -> Result<(), IoError> {
        for name in names {
            let position = self.position(name).ok_or_else(|| {
                IoError::malformed("requires_grad declared for a tensor that does not exist")
            })?;

            let entry = &mut self.entries[position];
            if entry.differentiable() == Some(false) {
                return Err(not_differentiable(entry));
            }
            entry.requires_grad = true;
        }

        Ok(())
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

    /// The entries in payload order.
    #[inline]
    pub fn entries(&self) -> &[EntryMetadata] {
        &self.entries
    }

    #[inline]
    /// The archive-level metadata: profile, application fields and declared digests.
    pub const fn metadata(&self) -> &ArchiveMetadata {
        &self.metadata
    }

    /// Looks up an entry by its exact name. No payload is read.
    pub fn entry(&self, name: &str) -> Option<&EntryMetadata> {
        self.position(name).map(|position| &self.entries[position])
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.order
            .binary_search_by(|&index| self.entries[index as usize].name().cmp(name))
            .ok()
            .map(|position| self.order[position] as usize)
    }

    /// Loads the entries named in `names`, in that order, and returns each with its name
    /// (`safetensors.safe_open` followed by `get_tensor`).
    ///
    /// Each entry is a fresh leaf with no gradient. An entry saved while it required gradients
    /// loads requiring them unless `context` opts out with
    /// [`LoadContext::with_restore_requires_grad`].
    ///
    /// Selection errors and the aggregate size limits are checked before any payload is read. The
    /// entries are returned only if every tensor loads completely and every declared digest
    /// matches.
    ///
    /// # Errors
    /// - [`IoErrorKind::MalformedData`] if a name is missing from the archive or repeated, a
    ///   payload is not a valid encoding, a selected custom-dtype entry is declared to require
    ///   gradients but its dtype cannot, or the profile does not satisfy the context's
    ///   requirement.
    /// - [`IoErrorKind::UnsupportedCodec`] if an entry's dtype or codec is unsupported or not
    ///   registered in `context`; [`IoErrorKind::UnsupportedVersion`] if its codec version is.
    /// - [`IoErrorKind::Limit`] if the header, the selection or an extent exceeds the context's
    ///   limits.
    /// - [`IoErrorKind::Integrity`] if a digest does not match, a required digest is missing, or
    ///   the archive was truncated or changed since it was opened.
    /// - [`IoErrorKind::Io`] if reading or seeking fails.
    /// - [`IoErrorKind::Tensor`] if a tensor cannot be built, or a saved `requires_grad` cannot be
    ///   restored because the runtime's catalog has no gradient support.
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
    ///
    /// # Errors
    /// The errors of [`Archive::load`], except that no name can be missing or repeated.
    pub fn load_all(
        &mut self,
        context: &LoadContext<'_>,
    ) -> Result<Vec<(String, Tensor)>, IoError> {
        self.check_selection(self.entries.len(), context)?;
        let selected: Vec<usize> = (0..self.entries.len()).collect();
        self.load_selected(&selected, context)
    }

    fn check_selection(&self, count: usize, context: &LoadContext<'_>) -> Result<(), IoError> {
        check("entries", context.limits().spec().entries, count)
    }

    fn load_selected(
        &mut self,
        selected: &[usize],
        context: &LoadContext<'_>,
    ) -> Result<Vec<(String, Tensor)>, IoError> {
        let limits = context.limits();
        check_profile(context.profile_requirement(), self.metadata.profile())?;
        limits.check_document(self.extent, (self.header_bytes, self.entries.len()))?;
        check("name_bytes", limits.spec().name_bytes, self.max_name_bytes)?;
        limits.check_depth(self.header_depth)?;

        let registrations = self.preflight(selected, (context, &limits))?;

        if self.reader.seek(SeekFrom::End(0))? != self.end {
            return Err(IoError::new(
                IoErrorKind::Integrity,
                "archive extent changed after inspection",
            ));
        }

        let mut session = context.session();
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

            let tensor = context.restore(tensor, entry.requires_grad)?;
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

            if entry.requires_grad && !registration.dtype().caps().is_differentiable() {
                return Err(not_differentiable(entry));
            }

            if context.digests_required() && entry.digest.is_none() {
                return Err(IoError::new(
                    IoErrorKind::Integrity,
                    "a digest is required but the selected entry declares none",
                ));
            }

            let extent = limits.tensor_extent(
                &entry.shape,
                (registration.dtype(), registration.identity().wire_width),
            )?;

            let selected_bytes = limits.spec().selected_bytes;
            native = native
                .checked_add(extent.native_bytes())
                .ok_or_else(|| exceeded("selected_bytes", selected_bytes, OVERFLOW))?;
            check("selected_bytes", selected_bytes, native)?;

            registrations.push(registration);
        }

        Ok(registrations)
    }
}

impl Archive<File> {
    /// Opens the archive file at `path` with the default read limits, accepting either profile
    /// (`safetensors.safe_open`).
    ///
    /// # Errors
    /// The errors of [`Archive::open_with`]; a file that cannot be opened is
    /// [`IoErrorKind::Io`].
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, IoError> {
        Self::open(File::open(path)?)
    }

    /// Opens the archive file at `path`, checked against `context`, as [`Archive::open_with`].
    ///
    /// # Errors
    /// The errors of [`Archive::open_with`]; a file that cannot be opened is
    /// [`IoErrorKind::Io`].
    pub fn open_file_with(
        path: impl AsRef<Path>,
        context: &LoadContext<'_>,
    ) -> Result<Self, IoError> {
        Self::open_with(File::open(path)?, context)
    }
}

fn check_profile(
    requirement: ProfileRequirement,
    profile: crate::io::ArchiveProfile,
) -> Result<(), IoError> {
    if !requirement.admits(profile) {
        return Err(IoError::malformed(
            "archive profile does not satisfy the context's requirement",
        ));
    }
    Ok(())
}

/// The single-tensor convention: exactly one entry, named `tensor`.
use crate::io::binary::SINGLE_TENSOR_NAME as SINGLE_NAME;

pub(in crate::io) fn read_single<R: Read + Seek>(
    reader: R,
    context: &LoadContext<'_>,
) -> Result<Tensor, IoError> {
    let mut archive = Archive::open_with(reader, context)?;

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
