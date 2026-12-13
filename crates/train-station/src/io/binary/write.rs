//! Archive writer: validates the whole batch before any byte is written, then streams the
//! header and each payload through the codecs in bounded chunks.
use std::io::{BufWriter, Cursor, Seek, SeekFrom, Write};
use std::path::Path;

use crate::Tensor;
use crate::io::json::Kind;
use crate::io::limits::{OVERFLOW, exceeded};
use crate::io::{
    CodecRegistration, CodecRegistry, Durability, IoError, IoErrorKind, Limits, WriteOptions,
    atomic,
};
use crate::runtime::MemoryDomain;

use super::digest::{DIGEST_BYTES, Tee, encode_hex};
use super::header::{
    Emitted, Field, FieldValue, LENGTH_BYTES, MAX_HEADER_BYTES, METADATA_KEY, Row,
    SafetensorsDtype, emit,
};
use super::profile::{
    ApplicationFields, ArchiveProfile, DIGEST_KEY, Extended, MANIFEST_KEY, PROFILE_KEY,
    PROFILE_VERSION, emit_manifest,
};

/// Settings for writing an archive: limits, codec registry, durability, profile, digests and
/// application fields.
///
/// Every entry that requires gradients is recorded in `__metadata__`, in either profile, so it
/// loads requiring them; save [`Tensor::detach`] to write plain data.
///
/// The defaults write the [`ArchiveProfile::TrainStationV1`] profile with the built-in codecs, the
/// default limits, [`Durability::Flush`], no digests and no application fields. Every setting is
/// checked before the first byte is written.
#[derive(Clone, Debug)]
pub struct ArchiveOptions<'a> {
    write: WriteOptions,
    registry: &'a CodecRegistry,
    durability: Durability,
    profile: ArchiveProfile,
    digests: bool,
    application: ApplicationFields,
}

impl Default for ArchiveOptions<'static> {
    fn default() -> Self {
        Self::new(CodecRegistry::builtins())
    }
}

impl<'a> ArchiveOptions<'a> {
    /// The default options with `registry` in place of the built-in codec registry.
    pub fn new(registry: &'a CodecRegistry) -> Self {
        Self {
            write: WriteOptions::default(),
            registry,
            durability: Durability::Flush,
            profile: ArchiveProfile::TrainStationV1,
            digests: false,
            application: ApplicationFields::new(),
        }
    }

    /// Sets the limits applied while writing: rank, extent, conversion staging, header size and
    /// entry count.
    #[inline]
    pub const fn with_write_options(mut self, write: WriteOptions) -> Self {
        self.write = write;
        self
    }

    #[inline]
    /// Selects the codec registry used to encode each tensor's dtype.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Sets the durability of [`save_archive`] and
    /// [`Tensor::save_with`](crate::Tensor::save_with); other writers ignore it.
    #[inline]
    pub const fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    #[inline]
    /// Selects plain safetensors ([`ArchiveProfile::Portable`]) or the Train Station v1
    /// profile. Portable archives hold only dtypes that have a safetensors code.
    pub const fn with_profile(mut self, profile: ArchiveProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Records a SHA-256 digest of every entry's encoded bytes, which readers verify on load.
    #[inline]
    pub const fn with_digests(mut self, digests: bool) -> Self {
        self.digests = digests;
        self
    }

    /// Sets the application string fields written to the archive's `__metadata__` header member.
    #[inline]
    pub fn with_application(mut self, application: ApplicationFields) -> Self {
        self.application = application;
        self
    }

    #[inline]
    /// The write limits.
    pub const fn write_options(&self) -> WriteOptions {
        self.write
    }

    #[inline]
    /// The codec registry.
    pub const fn registry(&self) -> &'a CodecRegistry {
        self.registry
    }

    #[inline]
    /// The durability used by file saves.
    pub const fn durability(&self) -> Durability {
        self.durability
    }

    #[inline]
    /// The archive profile.
    pub const fn profile(&self) -> ArchiveProfile {
        self.profile
    }

    #[inline]
    /// Whether digests are recorded.
    pub const fn digests(&self) -> bool {
        self.digests
    }

    #[inline]
    /// The application fields.
    pub const fn application(&self) -> &ApplicationFields {
        &self.application
    }
}

/// One validated entry: the borrowed tensor is the immutable snapshot of the batch.
struct Entry<'t, 'r> {
    name: &'t str,
    tensor: &'t Tensor,
    registration: &'r CodecRegistration,
    /// `None`: opaque `U8` entry described by the manifest.
    code: Option<SafetensorsDtype>,
    wire_bytes: usize,
    requires_grad: bool,
}

impl Entry<'_, '_> {
    /// File element width, which orders the payload so every entry starts element-aligned.
    fn alignment(&self) -> usize {
        self.code.map_or(1, SafetensorsDtype::width)
    }

    /// One traversal of this entry's canonical bytes into `tee`.
    fn encode(&self, tee: &mut Tee<'_>, limits: Limits) -> Result<(), IoError> {
        self.registration.encode(self.tensor, (tee, limits))?;
        Ok(())
    }
}

/// A fully validated archive: payload order, offsets and the header with digest slots.
pub(super) struct Plan<'t, 'r> {
    entries: Vec<Entry<'t, 'r>>,
    header: Vec<u8>,
    /// Header offset of each entry's digest, in payload order; empty without digests.
    slots: Vec<usize>,
    payload_bytes: usize,
    limits: Limits,
}

fn entry<'t, 'r>(
    (name, tensor): (&'t str, &'t Tensor),
    options: &ArchiveOptions<'r>,
    extended: &mut Vec<Extended>,
) -> Result<Entry<'t, 'r>, IoError> {
    let limits = options.write_options().limits();
    limits.check_name(name)?;

    if name == METADATA_KEY {
        return Err(IoError::malformed("entry name collides with __metadata__"));
    }

    if tensor.device().memory_domain() != MemoryDomain::Host {
        return Err(IoError::new(
            IoErrorKind::Tensor,
            "device tensor requires an explicit completed host transfer before saving",
        ));
    }

    tensor.eval()?;
    let dtype = tensor.dtype();
    let registration = options.registry().for_dtype(dtype.identity())?;
    let kind = Kind::from_dtype(dtype);

    if kind.is_some_and(|kind| registration.identity() != kind.codec_identity()) {
        return Err(IoError::new(
            IoErrorKind::UnsupportedCodec,
            "options registry does not bind the built-in wire codec",
        ));
    }

    let code = kind.and_then(SafetensorsDtype::from_kind);
    let codec = registration.identity();
    let wire_bytes = limits
        .tensor_extent(tensor.shape(), (dtype, codec.wire_width))?
        .wire_bytes();

    if code.is_none() {
        if options.profile() == ArchiveProfile::Portable {
            return Err(IoError::new(
                IoErrorKind::UnsupportedCodec,
                "dtype has no portable safetensors code",
            ));
        }

        if kind.is_none() && Kind::from_spelling(dtype.name()).is_some() {
            return Err(IoError::new(
                IoErrorKind::UnsupportedCodec,
                "custom dtype name collides with a built-in spelling",
            ));
        }

        for text in [dtype.name(), dtype.version(), codec.name, codec.version] {
            limits.check_name(text)?;
        }

        extended.push(Extended {
            name: name.to_owned(),
            dtype_name: dtype.name().to_owned(),
            dtype_version: dtype.version().to_owned(),
            shape: tensor.shape().to_vec(),
            codec_name: codec.name.to_owned(),
            codec_version: codec.version.to_owned(),
            wire_width: codec.wire_width,
        });
    }

    Ok(Entry {
        name,
        tensor,
        registration,
        code,
        wire_bytes,
        requires_grad: crate::io::json::write::requires_grad(tensor),
    })
}

impl<'t, 'r> Plan<'t, 'r> {
    /// Validates every entry and setting, orders the payload and builds the header. Nothing is
    /// written; any error here leaves the destination untouched.
    pub(super) fn new(
        batch: &[(&'t str, &'t Tensor)],
        options: &ArchiveOptions<'r>,
    ) -> Result<Self, IoError> {
        let limits = options.write_options().limits();
        limits.check_document(0, (0, batch.len()))?;

        let mut extended = Vec::new();
        let mut entries = batch
            .iter()
            .map(|&pair| entry(pair, options, &mut extended))
            .collect::<Result<Vec<_>, _>>()?;

        entries.sort_by(|left, right| {
            right
                .alignment()
                .cmp(&left.alignment())
                .then_with(|| left.name.cmp(right.name))
        });

        let mut names: Vec<&str> = entries.iter().map(|entry| entry.name).collect();
        names.sort_unstable();
        if names.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(IoError::malformed("repeated entry name"));
        }

        let mut payload_bytes = 0usize;
        let mut ranges = Vec::with_capacity(entries.len());
        for entry in &entries {
            let end = payload_bytes
                .checked_add(entry.wire_bytes)
                .ok_or_else(|| exceeded("encoded_bytes", limits.spec().encoded_bytes, OVERFLOW))?;
            ranges.push((payload_bytes, end));
            payload_bytes = end;
        }

        let fields = fields(&entries, extended, options)?;
        let rows = entries.iter().zip(&ranges).map(|(entry, &range)| Row {
            name: entry.name,
            code: entry.code.unwrap_or(SafetensorsDtype::U8),
            shape: if entry.code.is_some() {
                entry.tensor.shape()
            } else {
                std::slice::from_ref(&entry.wire_bytes)
            },
            range,
        });

        let Emitted { bytes, slots } = emit(&fields, rows);
        let total = payload_bytes
            .checked_add(bytes.len() + LENGTH_BYTES)
            .ok_or_else(|| exceeded("encoded_bytes", limits.spec().encoded_bytes, OVERFLOW))?;

        if bytes.len() > MAX_HEADER_BYTES {
            return Err(exceeded(
                "safetensors header_bytes",
                MAX_HEADER_BYTES,
                bytes.len(),
            ));
        }
        limits.check_document(total, (bytes.len(), entries.len()))?;

        let slots = if options.digests() {
            slot_per_entry(&entries, &fields, &slots)
        } else {
            Vec::new()
        };

        Ok(Self {
            entries,
            header: bytes,
            slots,
            payload_bytes,
            limits,
        })
    }

    /// Exact archive size in bytes.
    pub(super) fn total_len(&self) -> usize {
        LENGTH_BYTES + self.header.len() + self.payload_bytes
    }

    fn prefix(&self) -> [u8; LENGTH_BYTES] {
        (self.header.len() as u64).to_le_bytes()
    }

    /// Streams every payload in order, optionally hashing; returns digests in payload order.
    fn payload(
        &self,
        writer: &mut dyn Write,
        hashed: bool,
    ) -> Result<Vec<[u8; DIGEST_BYTES]>, IoError> {
        let mut digests = Vec::new();
        for entry in &self.entries {
            let mut tee = Tee::new(Some(&mut *writer), hashed);
            entry.encode(&mut tee, self.limits)?;
            digests.extend(tee.digest());
        }
        Ok(digests)
    }

    /// Generic writer. With digests this is two traversals of every payload: a hash pass over
    /// the immutable snapshots, then the write.
    pub(super) fn write<W: Write>(&mut self, writer: &mut W) -> Result<(), IoError> {
        if !self.slots.is_empty() {
            let mut digests = Vec::with_capacity(self.entries.len());
            for entry in &self.entries {
                let mut tee = Tee::new(None, true);
                entry.encode(&mut tee, self.limits)?;
                digests.extend(tee.digest());
            }

            for (&slot, digest) in self.slots.iter().zip(&digests) {
                self.header[slot..slot + 2 * DIGEST_BYTES].copy_from_slice(&encode_hex(digest));
            }
        }

        writer.write_all(&self.prefix())?;
        writer.write_all(&self.header)?;
        self.payload(writer, false)?;
        Ok(())
    }

    /// Seekable writer: one traversal through a hashing tee, then the fixed-width reserved
    /// digest fields are patched in place before the caller publishes the file.
    pub(super) fn write_patched<W: Write + Seek>(&mut self, writer: &mut W) -> Result<(), IoError> {
        if self.slots.is_empty() {
            return self.write(writer);
        }

        let start = writer.stream_position()?;
        writer.write_all(&self.prefix())?;
        writer.write_all(&self.header)?;

        let digests = self.payload(writer, true)?;
        let header_start = start + LENGTH_BYTES as u64;

        for (&slot, digest) in self.slots.iter().zip(&digests) {
            writer.seek(SeekFrom::Start(header_start + slot as u64))?;
            writer.write_all(&encode_hex(digest))?;
        }

        writer.seek(SeekFrom::Start(start + self.total_len() as u64))?;
        Ok(())
    }
}

/// `__metadata__` fields in ascending key order: application fields and the reserved ones.
fn fields(
    entries: &[Entry<'_, '_>],
    mut extended: Vec<Extended>,
    options: &ArchiveOptions<'_>,
) -> Result<Vec<Field>, IoError> {
    let limits = options.write_options().limits();
    let mut fields: Vec<Field> = options
        .application()
        .iter()
        .map(|(key, value)| {
            limits.check_name(key)?;
            Ok(Field {
                key: key.to_owned(),
                value: FieldValue::Text(value.to_owned()),
            })
        })
        .collect::<Result<_, IoError>>()?;

    if options.profile() == ArchiveProfile::TrainStationV1 {
        extended.sort_by(|left, right| left.name.cmp(&right.name));
        fields.push(Field {
            key: PROFILE_KEY.to_owned(),
            value: FieldValue::Text(PROFILE_VERSION.to_owned()),
        });
        fields.push(Field {
            key: MANIFEST_KEY.to_owned(),
            value: FieldValue::Text(emit_manifest(&extended)),
        });
    }

    fields.extend(super::requires_grad::field(
        entries
            .iter()
            .filter(|entry| entry.requires_grad)
            .map(|entry| entry.name)
            .collect(),
    ));

    if options.digests() {
        let mut names: Vec<String> = entries.iter().map(|entry| entry.name.to_owned()).collect();
        names.sort();
        fields.push(Field {
            key: DIGEST_KEY.to_owned(),
            value: FieldValue::Digests(names),
        });
    }

    fields.sort_by(|left, right| left.key.cmp(&right.key));
    Ok(fields)
}

/// Maps the header's digest slots (in name order) to payload order.
fn slot_per_entry(entries: &[Entry<'_, '_>], fields: &[Field], slots: &[usize]) -> Vec<usize> {
    let names = fields
        .iter()
        .find_map(|field| match &field.value {
            FieldValue::Digests(names) => Some(names),
            FieldValue::Text(_) => None,
        })
        .expect("digest option adds the digest field");

    entries
        .iter()
        .map(|entry| {
            let rank = names
                .binary_search_by(|known| known.as_str().cmp(entry.name))
                .expect("every entry name is listed");
            slots[rank]
        })
        .collect()
}

/// Writes the named tensors to `writer` as a safetensors-framed archive
/// (`safetensors.torch.save`). The names of tensors that require gradients are recorded so they
/// load requiring them (`torch.save`).
///
/// The archive is validated in full before the first byte is written. A writer that fails
/// midway may hold a partial archive; use [`save_archive`] for all-or-nothing file replacement.
/// With digests the payload is traversed twice.
///
/// # Errors
/// - [`IoErrorKind::MalformedData`] if an entry name is repeated or is `__metadata__`.
/// - [`IoErrorKind::Tensor`] if a tensor is not on a host device or cannot be realized.
/// - [`IoErrorKind::UnsupportedCodec`] if the registry has no codec for a dtype or does not
///   bind the built-in codec, the profile is [`ArchiveProfile::Portable`] and a dtype has no
///   safetensors code, or a custom dtype name collides with a built-in spelling.
/// - [`IoErrorKind::Limit`] if the entry count, a name, a rank, an extent, the header or the
///   archive size exceeds the write limits.
/// - [`IoErrorKind::Io`] if `writer` fails.
pub fn write_archive<W: Write>(
    writer: W,
    entries: &[(&str, &Tensor)],
    options: &ArchiveOptions<'_>,
) -> Result<(), IoError> {
    let mut plan = Plan::new(entries, options)?;
    let mut buffered =
        BufWriter::with_capacity(options.write_options().limits().buffer_capacity(), writer);
    plan.write(&mut buffered)?;
    buffered.flush()?;
    Ok(())
}

/// Atomically replaces the file at `path` with an archive of the named tensors
/// (`safetensors.torch.save_file`).
///
/// A failure before the replacement keeps the old file and removes the temporary file.
///
/// # Errors
/// The errors of [`write_archive`], where [`IoErrorKind::Io`] also covers failing to create the
/// temporary file, and:
/// - [`IoErrorKind::FileCommit`] if replacing the destination failed; the old file is kept.
/// - [`IoErrorKind::Durability`] if the file was replaced but the sync requested by
///   [`Durability::Sync`] could not be confirmed.
pub fn save_archive(
    path: impl AsRef<Path>,
    entries: &[(&str, &Tensor)],
    options: &ArchiveOptions<'_>,
) -> Result<(), IoError> {
    let mut plan = Plan::new(entries, options)?;
    atomic::write_atomic(path.as_ref(), options.durability(), |file| {
        let mut buffered =
            BufWriter::with_capacity(options.write_options().limits().buffer_capacity(), file);
        plan.write_patched(&mut buffered)?;
        buffered.flush()?;
        Ok(())
    })
}

/// The archive as one exactly sized `Vec` (one allocation); digests take a single traversal.
pub(in crate::io) fn to_vec(
    entries: &[(&str, &Tensor)],
    options: &ArchiveOptions<'_>,
) -> Result<Vec<u8>, IoError> {
    let mut plan = Plan::new(entries, options)?;
    let mut cursor = Cursor::new(Vec::with_capacity(plan.total_len()));
    plan.write_patched(&mut cursor)?;
    Ok(cursor.into_inner())
}
