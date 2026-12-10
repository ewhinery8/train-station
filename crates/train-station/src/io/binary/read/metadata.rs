//! Validated entry descriptions and header/profile/codec binding.
use std::borrow::Cow;
use std::ops::Range;

use crate::io::binary::digest::DIGEST_BYTES;
use crate::io::binary::header::{RawTensor, SafetensorsDtype, unsupported_bits};
use crate::io::binary::profile::{
    ApplicationFields, ArchiveProfile, DIGEST_KEY, Extended, MANIFEST_KEY, PROFILE_KEY,
    PROFILE_VERSION, RESERVED_PREFIX, parse_digests, parse_manifest, sort_unique,
};
use crate::io::json::Kind;
use crate::io::limits::limit;
use crate::io::{CodecRegistration, CodecRegistry, IoError, IoErrorKind, Limits};

/// How an extended entry's logical values are encoded inside its opaque `U8` payload.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ExtendedEncoding {
    codec_name: Box<str>,
    codec_version: Box<str>,
    wire_width: usize,
}

impl ExtendedEncoding {
    #[inline]
    /// Codec name declared by the extended-entry manifest.
    pub fn codec_name(&self) -> &str {
        &self.codec_name
    }

    #[inline]
    /// Codec version declared by the extended-entry manifest.
    pub fn codec_version(&self) -> &str {
        &self.codec_version
    }

    /// Bytes per logical element.
    #[inline]
    pub const fn wire_width(&self) -> usize {
        self.wire_width
    }
}

/// Physical representation of one entry.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Encoding {
    /// An ordinary safetensors entry whose code names the logical dtype.
    Safetensors(SafetensorsDtype),
    /// A physical `U8` entry carrying canonical codec bytes of another logical type.
    Extended(ExtendedEncoding),
    /// A recognized safetensors dtype without a Train Station logical type. The raw code is
    /// [`EntryMetadata::dtype_name`]; selecting this entry fails with `UnsupportedCodec`.
    UnsupportedSafetensors,
}

/// Validated description of one entry, available without reading any payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntryMetadata {
    pub(super) name: Box<str>,
    pub(super) shape: Box<[usize]>,
    dtype_name: Cow<'static, str>,
    dtype_version: Cow<'static, str>,
    encoding: Encoding,
    pub(super) range: (usize, usize),
    pub(super) digest: Option<[u8; DIGEST_BYTES]>,
}

impl EntryMetadata {
    #[inline]
    /// Exact entry name declared in the header.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Logical shape (the physical shape of an extended entry is its byte count).
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Logical dtype name, for example `f32` or `i128`; the raw safetensors code for an
    /// [`Encoding::UnsupportedSafetensors`] entry.
    #[inline]
    pub fn dtype_name(&self) -> &str {
        &self.dtype_name
    }

    /// Logical dtype version, or an empty string for an unsupported safetensors entry.
    #[inline]
    pub fn dtype_version(&self) -> &str {
        &self.dtype_version
    }

    #[inline]
    /// Physical encoding established when the header was validated.
    pub const fn encoding(&self) -> &Encoding {
        &self.encoding
    }

    /// Payload range, relative to the first payload byte.
    #[inline]
    pub const fn wire_range(&self) -> Range<usize> {
        self.range.0..self.range.1
    }

    #[inline]
    /// Bytes in this entry's declared wire payload range.
    pub const fn wire_bytes(&self) -> usize {
        self.range.1 - self.range.0
    }

    /// Declared SHA-256 of exactly the wire range, if the archive declares one.
    #[inline]
    pub const fn sha256(&self) -> Option<&[u8; DIGEST_BYTES]> {
        self.digest.as_ref()
    }
}

pub(super) struct Metadata {
    pub(super) application: ApplicationFields,
    pub(super) profile: ArchiveProfile,
    manifest: Vec<Extended>,
    pub(super) digests: Vec<(String, [u8; DIGEST_BYTES])>,
}

/// Splits `__metadata__` into application fields and the reserved profile, manifest and digest
/// declarations; marker, manifest and unknown reserved names must be consistent.
pub(super) fn metadata(
    raw: Option<Vec<(String, String)>>,
    limits: &Limits,
) -> Result<Metadata, IoError> {
    let mut pairs = raw.unwrap_or_default();
    sort_unique(&mut pairs, "metadata field")?;
    let (mut application, mut marker, mut manifest, mut digests) =
        (ApplicationFields::new(), None, None, None);

    for (key, value) in pairs {
        limits.check_name(&key)?;
        if !key.starts_with(RESERVED_PREFIX) {
            application.insert(key, value)?;
            continue;
        }

        match key.as_str() {
            PROFILE_KEY => marker = Some(value),
            MANIFEST_KEY => manifest = Some(value),
            DIGEST_KEY => digests = Some(value),
            _ => {
                return Err(IoError::malformed(
                    "unknown reserved train_station. metadata field",
                ));
            }
        }
    }

    let digests = digests
        .map(|text| parse_digests(&text, limits))
        .transpose()?;

    let (profile, manifest) = match (marker, manifest) {
        (None, None) => (ArchiveProfile::Portable, Vec::new()),
        (None, Some(_)) => return Err(IoError::malformed("manifest without a profile marker")),
        (Some(_), None) => return Err(IoError::malformed("profile marker without a manifest")),
        (Some(marker), Some(text)) => {
            if marker != PROFILE_VERSION {
                return Err(IoError::new(
                    IoErrorKind::UnsupportedVersion,
                    "unsupported Train Station profile version",
                ));
            }
            (
                ArchiveProfile::TrainStationV1,
                parse_manifest(&text, limits)?,
            )
        }
    };

    Ok(Metadata {
        application,
        profile,
        manifest,
        digests: digests.unwrap_or_default(),
    })
}

/// A header row with checked integers, before it is bound to a dtype.
pub(super) struct Row {
    raw: RawTensor,
    shape: Vec<usize>,
    range: (usize, usize),
}

pub(super) fn rows(
    raw: Vec<RawTensor>,
    (limits, payload): (&Limits, usize),
) -> Result<Vec<Row>, IoError> {
    let convert = |value: u64| {
        usize::try_from(value)
            .map_err(|_| IoError::malformed("header integer exceeds the address space"))
    };

    let mut rows = Vec::with_capacity(raw.len());
    for tensor in raw {
        limits.check_name(&tensor.name)?;

        if tensor.shape.len() > limits.spec().rank {
            return Err(limit("rank exceeds policy"));
        }

        let shape = tensor
            .shape
            .iter()
            .map(|&dimension| convert(dimension))
            .collect::<Result<Vec<_>, _>>()?;
        let range = (convert(tensor.range.0)?, convert(tensor.range.1)?);

        rows.push(Row {
            raw: tensor,
            shape,
            range,
        });
    }

    rows.sort_by(|left, right| {
        left.range
            .cmp(&right.range)
            .then_with(|| left.raw.name.cmp(&right.raw.name))
    });

    // Exact nonoverlapping coverage: no gap, overlap, reversed range or trailing byte.
    let mut cursor = 0usize;
    for row in &rows {
        if row.range.0 != cursor || row.range.1 < row.range.0 {
            return Err(IoError::malformed(
                "tensor ranges leave a gap, overlap or are reversed",
            ));
        }
        limits.check_range((row.range.0, row.range.1 - row.range.0), payload)?;
        cursor = row.range.1;
    }

    if cursor != payload {
        return Err(IoError::malformed(
            "payload bytes are not covered by tensor ranges",
        ));
    }

    Ok(rows)
}

/// Checks the physical extent even when the recognized dtype cannot be decoded.
fn safetensors_entry(row: Row) -> Result<EntryMetadata, IoError> {
    let length = row.range.1 - row.range.0;
    let code = SafetensorsDtype::from_code(&row.raw.dtype);

    let (dtype_name, dtype_version, encoding, wire) = if let Some(code) = code {
        let kind = code.kind();
        let wire = row
            .shape
            .iter()
            .try_fold(code.width(), |product, &dimension| {
                product.checked_mul(dimension)
            })
            .ok_or_else(|| limit("tensor size overflow"))?;

        (
            Cow::Borrowed(kind.dtype().name()),
            Cow::Borrowed(kind.dtype().version()),
            Encoding::Safetensors(code),
            wire,
        )
    } else {
        let bits = unsupported_bits(&row.raw.dtype).ok_or_else(|| {
            IoError::new(
                IoErrorKind::UnsupportedCodec,
                format!(
                    "entry `{}` has unknown safetensors dtype code `{}`",
                    row.raw.name, row.raw.dtype
                ),
            )
        })?;
        let bits = row
            .shape
            .iter()
            .try_fold(bits, |product, &dimension| product.checked_mul(dimension))
            .ok_or_else(|| limit("tensor size overflow"))?;

        if !bits.is_multiple_of(8) {
            return Err(IoError::malformed(
                "sub-byte tensor does not end on a byte boundary",
            ));
        }

        (
            Cow::Owned(row.raw.dtype),
            Cow::Borrowed(""),
            Encoding::UnsupportedSafetensors,
            bits / 8,
        )
    };

    if wire != length {
        return Err(IoError::malformed(
            "range length does not match shape and dtype",
        ));
    }

    Ok(EntryMetadata {
        name: row.raw.name.into_boxed_str(),
        shape: row.shape.into_boxed_slice(),
        dtype_name,
        dtype_version,
        encoding,
        range: row.range,
        digest: None,
    })
}

/// Binds one row to its logical type. `extended` is the manifest entry for this name, if any.
fn entry(row: Row, extended: Option<&Extended>, limits: &Limits) -> Result<EntryMetadata, IoError> {
    let Some(manifest) = extended else {
        return safetensors_entry(row);
    };

    if Kind::from_spelling(&manifest.dtype_name)
        .and_then(SafetensorsDtype::from_kind)
        .is_some()
    {
        return Err(IoError::malformed(
            "manifest lists a dtype that has a native safetensors code",
        ));
    }

    if manifest.shape.len() > limits.spec().rank || manifest.wire_width == 0 {
        return Err(IoError::malformed(
            "manifest rank exceeds policy or zero wire width",
        ));
    }

    let wire = manifest
        .shape
        .iter()
        .try_fold(1usize, |product, &dimension| product.checked_mul(dimension))
        .and_then(|elements| elements.checked_mul(manifest.wire_width))
        .ok_or_else(|| limit("extended entry size overflow"))?;

    if row.raw.dtype != SafetensorsDtype::U8.code()
        || row.shape != [wire]
        || row.range.1 - row.range.0 != wire
    {
        return Err(IoError::malformed(
            "extended entry is not the opaque U8 payload its manifest describes",
        ));
    }

    Ok(EntryMetadata {
        name: row.raw.name.into_boxed_str(),
        shape: manifest.shape.clone().into_boxed_slice(),
        dtype_name: Cow::Owned(manifest.dtype_name.clone()),
        dtype_version: Cow::Owned(manifest.dtype_version.clone()),
        encoding: Encoding::Extended(ExtendedEncoding {
            codec_name: manifest.codec_name.clone().into(),
            codec_version: manifest.codec_version.clone().into(),
            wire_width: manifest.wire_width,
        }),
        range: row.range,
        digest: None,
    })
}

pub(super) fn resolve<'c>(
    registry: &'c CodecRegistry,
    entry: &EntryMetadata,
) -> Result<&'c CodecRegistration, IoError> {
    match &entry.encoding {
        Encoding::Safetensors(code) => {
            let kind = code.kind();
            let registration = registry.for_dtype(kind.dtype().identity())?;

            if registration.identity() != kind.codec_identity() {
                return Err(IoError::new(
                    IoErrorKind::UnsupportedCodec,
                    "context registry does not bind the built-in wire codec",
                ));
            }

            Ok(registration)
        }
        Encoding::Extended(extended) => registry.resolve(
            (&entry.dtype_name, &entry.dtype_version),
            (
                &extended.codec_name,
                &extended.codec_version,
                extended.wire_width,
            ),
        ),
        Encoding::UnsupportedSafetensors => Err(IoError::new(
            IoErrorKind::UnsupportedCodec,
            format!(
                "entry `{}` has unsupported safetensors dtype code `{}`",
                entry.name, entry.dtype_name
            ),
        )),
    }
}

/// Binds every row to its entry and checks the manifest has no orphan.
pub(super) fn bind(
    rows: Vec<Row>,
    parsed: &Metadata,
    limits: &Limits,
) -> Result<(Vec<EntryMetadata>, Vec<u32>), IoError> {
    let mut matched = 0usize;
    let mut entries = Vec::with_capacity(rows.len());

    for row in rows {
        let extended = parsed
            .manifest
            .binary_search_by(|known| known.name.as_str().cmp(&row.raw.name))
            .ok()
            .map(|position| &parsed.manifest[position]);
        matched += usize::from(extended.is_some());
        entries.push(entry(row, extended, limits)?);
    }

    if matched != parsed.manifest.len() {
        return Err(IoError::malformed(
            "manifest entry without a physical tensor",
        ));
    }

    let mut order: Vec<u32> = (0..entries.len() as u32).collect();
    order.sort_by(|&left, &right| {
        entries[left as usize]
            .name
            .cmp(&entries[right as usize].name)
    });

    if order
        .windows(2)
        .any(|pair| entries[pair[0] as usize].name == entries[pair[1] as usize].name)
    {
        return Err(IoError::malformed("repeated tensor name"));
    }

    Ok((entries, order))
}
