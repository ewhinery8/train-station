//! Profile marker, extended-entry manifest, digest declarations and application fields.
//! The format is specified in docs/file-formats.md in the repository.
use std::io::Read;

use crate::io::json::lexer::Lexer;
use crate::io::{IoError, IoErrorKind, Limits, LimitsSpec};

/// Namespace owned by this crate; application fields may not use it.
pub(in crate::io) const RESERVED_PREFIX: &str = "train_station.";
pub(in crate::io) const PROFILE_KEY: &str = "train_station.profile";
pub(in crate::io) const MANIFEST_KEY: &str = "train_station.manifest";
pub(in crate::io) const DIGEST_KEY: &str = "train_station.sha256";
/// The only profile value this reader understands.
pub(in crate::io) const PROFILE_VERSION: &str = "1";
pub(in crate::io) const MANIFEST_VERSION: u64 = 1;

/// Wire profile of an archive: plain safetensors or safetensors plus Train Station metadata.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ArchiveProfile {
    /// Plain safetensors: only dtypes with native codes, no Train Station metadata. As a
    /// reader result: no profile marker was present.
    Portable,
    /// Native codes where they exist; other logical types become opaque `U8` entries described
    /// by a manifest. The default writer profile.
    #[default]
    TrainStationV1,
}

/// The archive profile a reader requires; the default accepts both.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum ProfileRequirement {
    #[default]
    /// Accepts either archive profile.
    Any,
    /// Accepts only plain safetensors, rejecting archives with the Train Station profile marker.
    Portable,
    /// Accepts only archives with the profile marker, rejecting plain safetensors and archives
    /// whose metadata was stripped.
    TrainStationV1,
}

impl ProfileRequirement {
    #[inline]
    /// Whether this reader requirement accepts the supplied archive profile.
    pub const fn admits(self, profile: ArchiveProfile) -> bool {
        matches!(
            (self, profile),
            (Self::Any, _)
                | (Self::Portable, ArchiveProfile::Portable)
                | (Self::TrainStationV1, ArchiveProfile::TrainStationV1)
        )
    }
}

/// Application string fields of an archive header, kept sorted by key. The `train_station.`
/// prefix is reserved for profile, manifest and digest fields; keys using it are rejected.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ApplicationFields {
    fields: Vec<(String, String)>,
}

impl ApplicationFields {
    #[inline]
    /// Creates an empty set of application fields.
    pub const fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Sets field `key` to `value` and returns the previous value, if any.
    ///
    /// # Errors
    /// [`IoErrorKind::MalformedData`] if `key` starts with the reserved `train_station.` prefix.
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<Option<String>, IoError> {
        let key = key.into();
        if key.starts_with(RESERVED_PREFIX) {
            return Err(IoError::malformed(
                "application field collides with the reserved train_station. namespace",
            ));
        }

        let value = value.into();
        Ok(
            match self
                .fields
                .binary_search_by(|(known, _)| known.as_str().cmp(&key))
            {
                Ok(position) => Some(std::mem::replace(&mut self.fields[position].1, value)),
                Err(position) => {
                    self.fields.insert(position, (key, value));
                    None
                }
            },
        )
    }

    /// Looks up an application field by its exact key.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .binary_search_by(|(known, _)| known.as_str().cmp(key))
            .ok()
            .map(|position| self.fields[position].1.as_str())
    }

    /// Fields in ascending key order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &str)> {
        self.fields
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }

    #[inline]
    /// Number of application fields.
    pub const fn len(&self) -> usize {
        self.fields.len()
    }

    #[inline]
    /// Whether no application fields are present.
    pub const fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}

/// Archive-level facts read from the header: application fields, the parsed profile and the
/// declared SHA-256 digests (structurally validated, not yet verified against payload bytes).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArchiveMetadata {
    application: ApplicationFields,
    profile: ArchiveProfile,
    digests: Vec<(String, [u8; 32])>,
}

impl ArchiveMetadata {
    pub(super) const fn new(
        application: ApplicationFields,
        profile: ArchiveProfile,
        digests: Vec<(String, [u8; 32])>,
    ) -> Self {
        Self {
            application,
            profile,
            digests,
        }
    }

    #[inline]
    /// Application fields declared in the archive header.
    pub const fn application(&self) -> &ApplicationFields {
        &self.application
    }

    /// `Portable` when no profile marker was present.
    #[inline]
    pub const fn profile(&self) -> ArchiveProfile {
        self.profile
    }

    /// Declared digests in ascending entry-name order.
    #[inline]
    pub const fn digests(&self) -> &[(String, [u8; 32])] {
        self.digests.as_slice()
    }

    /// Declared payload digest for an entry; this accessor does not verify payload bytes.
    pub fn sha256(&self, name: &str) -> Option<&[u8; 32]> {
        self.digests
            .binary_search_by(|(known, _)| known.as_str().cmp(name))
            .ok()
            .map(|position| &self.digests[position].1)
    }
}

/// One extended entry as the manifest describes it.
pub(super) struct Extended {
    pub(super) name: String,
    pub(super) dtype_name: String,
    pub(super) dtype_version: String,
    pub(super) shape: Vec<usize>,
    pub(super) codec_name: String,
    pub(super) codec_version: String,
    pub(super) wire_width: usize,
}

/// Rejects repeated keys in a list sorted by key.
pub(super) fn sort_unique<T>(pairs: &mut [(String, T)], what: &'static str) -> Result<(), IoError> {
    pairs.sort_by(|left, right| left.0.cmp(&right.0));

    if pairs.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(IoError::malformed(format!("repeated {what} name")));
    }

    Ok(())
}

/// Name-sorted digest declarations: each value is exactly 64 lowercase hexadecimal digits.
pub(super) fn parse_digests(
    text: &str,
    limits: &Limits,
) -> Result<Vec<(String, [u8; 32])>, IoError> {
    let mut pairs = parse_text(text, ("sha256", limits), |lexer| {
        lexer.begin(b'{')?;
        let mut pairs = Vec::new();
        let mut first = true;

        while lexer.next(&mut first, b'}')? {
            if pairs.len() >= limits.spec().entries {
                return Err(crate::io::limits::limit(
                    "digest entry count exceeds policy",
                ));
            }

            let name = bounded_name(lexer, limits.spec().name_bytes)?;
            lexer.colon()?;
            pairs.push((name, lexer.string(text.len())?));
        }

        Ok(pairs)
    })?;

    sort_unique(&mut pairs, "digest")?;
    pairs
        .into_iter()
        .map(|(name, hex)| {
            crate::io::binary::digest::decode_hex(&hex)
                .map(|digest| (name, digest))
                .ok_or_else(|| IoError::malformed("digest is not 64 lowercase hexadecimal digits"))
        })
        .collect()
}

pub(super) fn bounded_name<R: Read>(
    lexer: &mut Lexer<R>,
    maximum: usize,
) -> Result<String, IoError> {
    lexer.string(maximum).map_err(|error| {
        if error.kind() == IoErrorKind::Limit && error.to_string() == "decoded token exceeds policy"
        {
            crate::io::limits::limit("decoded name exceeds policy")
        } else {
            error
        }
    })
}

pub(super) fn parse_text<T>(
    text: &str,
    policy: (&str, &Limits),
    parse: impl FnOnce(&mut Lexer<&[u8]>) -> Result<T, IoError>,
) -> Result<T, IoError> {
    let (field, policy) = policy;

    // This JSON is already bounded by the containing header's byte policy. It does not
    // increase header depth, but keeps the parser's own nesting ceiling of 128.
    let limits = Limits::try_new(LimitsSpec {
        encoded_bytes: text.len(),
        name_bytes: text.len(),
        depth: 128,
        ..policy.spec()
    })?;

    let mut lexer = Lexer::new(text.as_bytes(), limits);
    parse(&mut lexer)
        .and_then(|value| lexer.end().map(|()| value))
        .map_err(|error| match error.kind() {
            IoErrorKind::MalformedData => {
                IoError::malformed(format!("invalid train_station.{field} field: {error}"))
            }
            _ => error,
        })
}

/// Reads the version before interpreting the v1 entry grammar.
fn manifest_version(text: &str, limits: &Limits) -> Result<u64, IoError> {
    let version = parse_text(text, ("manifest", limits), |lexer| {
        lexer.begin(b'{')?;
        let mut version = None;
        let mut first = true;

        while lexer.next(&mut first, b'}')? {
            let key = lexer.string(text.len())?;
            lexer.colon()?;

            if key == "version" {
                if version.replace(lexer.unsigned_exact()?).is_some() {
                    return Err(lexer.error("repeated manifest version"));
                }
            } else {
                lexer.skip()?;
            }
        }

        Ok(version)
    })?;
    version.ok_or_else(|| IoError::malformed("manifest has no version"))
}

struct Descriptor {
    name: String,
    version: String,
    width: Option<u64>,
}

fn descriptor<R: Read>(lexer: &mut Lexer<R>, maximum: usize) -> Result<Descriptor, IoError> {
    lexer.begin(b'{')?;
    let (mut name, mut version, mut width) = (None, None, None);
    let mut first = true;

    while lexer.next(&mut first, b'}')? {
        let key = lexer.string(maximum)?;

        let repeated = match key.as_str() {
            "name" => {
                lexer.colon()?;
                name.replace(lexer.string(maximum)?).is_some()
            }
            "version" => {
                lexer.colon()?;
                version.replace(lexer.string(maximum)?).is_some()
            }
            "wire_width" => {
                lexer.colon()?;
                width.replace(lexer.unsigned_exact()?).is_some()
            }
            _ => return Err(lexer.error("unknown descriptor member")),
        };

        if repeated {
            return Err(lexer.error("repeated descriptor member"));
        }
    }

    match (name, version) {
        (Some(name), Some(version)) => Ok(Descriptor {
            name,
            version,
            width,
        }),
        _ => Err(lexer.error("descriptor needs name and version")),
    }
}

struct Entry(Descriptor, Vec<u64>, Descriptor);

fn entry<R: Read>(lexer: &mut Lexer<R>, policy: (usize, &Limits)) -> Result<Entry, IoError> {
    let (maximum, limits) = policy;
    lexer.begin(b'{')?;
    let (mut dtype, mut shape, mut codec) = (None, None, None);
    let mut first = true;

    while lexer.next(&mut first, b'}')? {
        let key = lexer.string(maximum)?;

        let repeated = match key.as_str() {
            "dtype" => {
                lexer.colon()?;
                dtype.replace(descriptor(lexer, maximum)?).is_some()
            }
            "shape" => {
                lexer.colon()?;
                shape.replace(dimensions(lexer, limits)?).is_some()
            }
            "codec" => {
                lexer.colon()?;
                codec.replace(descriptor(lexer, maximum)?).is_some()
            }
            _ => return Err(lexer.error("unknown manifest entry member")),
        };

        if repeated {
            return Err(lexer.error("repeated manifest entry member"));
        }
    }

    match (dtype, shape, codec) {
        (Some(dtype), Some(shape), Some(codec)) => Ok(Entry(dtype, shape, codec)),
        _ => Err(lexer.error("entry needs dtype, shape and codec")),
    }
}

fn dimensions<R: Read>(lexer: &mut Lexer<R>, limits: &Limits) -> Result<Vec<u64>, IoError> {
    lexer.begin(b'[')?;
    let mut shape = Vec::new();
    let mut first = true;

    while lexer.next(&mut first, b']')? {
        if shape.len() >= limits.spec().rank {
            return Err(IoError::malformed(
                "manifest rank exceeds policy or zero wire width",
            ));
        }

        shape.push(lexer.unsigned_exact()?);
    }

    Ok(shape)
}

fn entries<R: Read>(
    lexer: &mut Lexer<R>,
    policy: (usize, &Limits),
) -> Result<Vec<(String, Entry)>, IoError> {
    let (maximum, limits) = policy;
    lexer.begin(b'{')?;
    let mut entries = Vec::new();
    let mut first = true;

    while lexer.next(&mut first, b'}')? {
        if entries.len() >= limits.spec().entries {
            return Err(crate::io::limits::limit(
                "manifest entry count exceeds policy",
            ));
        }

        let key = bounded_name(lexer, limits.spec().name_bytes)?;
        lexer.colon()?;
        entries.push((key, entry(lexer, (maximum, limits))?));
    }

    Ok(entries)
}

fn manifest(text: &str, limits: &Limits) -> Result<Vec<(String, Entry)>, IoError> {
    parse_text(text, ("manifest", limits), |lexer| {
        lexer.begin(b'{')?;
        let (mut version, mut parsed_entries) = (None, None);
        let mut first = true;

        while lexer.next(&mut first, b'}')? {
            let key = lexer.string(text.len())?;

            let repeated = match key.as_str() {
                "version" => {
                    lexer.colon()?;
                    version.replace(lexer.unsigned_exact()?).is_some()
                }
                "entries" => {
                    lexer.colon()?;
                    parsed_entries
                        .replace(entries(lexer, (text.len(), limits))?)
                        .is_some()
                }
                _ => return Err(lexer.error("unknown manifest member")),
            };

            if repeated {
                return Err(lexer.error("repeated manifest member"));
            }
        }

        match (version, parsed_entries) {
            (Some(MANIFEST_VERSION), Some(entries)) => Ok(entries),
            _ => Err(lexer.error("manifest needs version 1 and entries")),
        }
    })
}

/// Name-sorted extended entries from the manifest text.
pub(super) fn parse_manifest(text: &str, limits: &Limits) -> Result<Vec<Extended>, IoError> {
    if manifest_version(text, limits)? != MANIFEST_VERSION {
        return Err(IoError::new(
            IoErrorKind::UnsupportedVersion,
            "unsupported Train Station manifest version",
        ));
    }

    let mut pairs = manifest(text, limits)?;
    sort_unique(&mut pairs, "manifest entry")?;

    pairs
        .into_iter()
        .map(|(name, Entry(dtype, shape, codec))| {
            let (None, Some(width)) = (dtype.width, codec.width) else {
                return Err(IoError::malformed(
                    "manifest dtype must not carry a wire width and codec must",
                ));
            };

            let convert = |value: u64| {
                usize::try_from(value)
                    .map_err(|_| IoError::malformed("manifest integer exceeds usize"))
            };

            Ok(Extended {
                name,
                dtype_name: dtype.name,
                dtype_version: dtype.version,
                shape: shape
                    .into_iter()
                    .map(convert)
                    .collect::<Result<Vec<_>, _>>()?,
                codec_name: codec.name,
                codec_version: codec.version,
                wire_width: convert(width)?,
            })
        })
        .collect()
}

pub(super) fn json_string(out: &mut String, text: &str) {
    let mut bytes = Vec::new();
    crate::io::json::format::write_string(&mut bytes, text).expect("writing to a Vec cannot fail");
    out.push_str(std::str::from_utf8(&bytes).expect("escaped JSON is UTF-8"));
}

/// The manifest text for name-sorted extended entries, in the canonical compact form.
pub(super) fn emit_manifest(entries: &[Extended]) -> String {
    let mut out = String::from("{\"version\":1,\"entries\":{");
    for (position, entry) in entries.iter().enumerate() {
        if position != 0 {
            out.push(',');
        }

        json_string(&mut out, &entry.name);
        out.push_str(":{\"dtype\":{\"name\":");
        json_string(&mut out, &entry.dtype_name);
        out.push_str(",\"version\":");
        json_string(&mut out, &entry.dtype_version);
        out.push_str("},\"shape\":[");

        for (index, dimension) in entry.shape.iter().enumerate() {
            if index != 0 {
                out.push(',');
            }
            out.push_str(&dimension.to_string());
        }

        out.push_str("],\"codec\":{\"name\":");
        json_string(&mut out, &entry.codec_name);
        out.push_str(",\"version\":");
        json_string(&mut out, &entry.codec_version);
        out.push_str(&format!(",\"wire_width\":{}}}}}", entry.wire_width));
    }

    out.push_str("}}");
    out
}
