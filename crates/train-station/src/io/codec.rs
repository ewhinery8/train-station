//! Typed codecs and the registry that selects one per dtype or wire identity.
use std::fmt;
use std::io::{Read, Write};
use std::mem::size_of;
use std::sync::OnceLock;

use crate::dtype::DtypeIdentity;
use crate::io::limits::{OVERFLOW, exceeded};
use crate::io::{IoError, IoErrorKind, Limits, TensorExtent};
use crate::{Dtype, Element, Runtime, Tensor, TensorBuilder};

/// Wire identity of a codec: a stable name, a version and the bytes per element.
///
/// Registering a codec requires a nonempty name and version and a positive width.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CodecIdentity {
    /// Stable codec name written to the file.
    pub name: &'static str,
    /// Version of the encoding.
    pub version: &'static str,
    /// Encoded bytes per element, excluding native padding.
    pub wire_width: usize,
}

/// Converts one element type to and from its wire bytes.
///
/// The registry always passes slices of exactly `ID.wire_width` bytes. Implementations must
/// validate their input and never write native padding.
///
/// Register an implementation in a [`CodecRegistry`] to save and load a custom dtype.
pub trait Codec: 'static {
    /// Native element type converted by this codec.
    type Element: Element;
    /// Name, version and element width of the wire encoding.
    const ID: CodecIdentity;
    /// Writes `value` into `bytes`, which has exactly `ID.wire_width` bytes.
    ///
    /// # Errors
    /// [`IoErrorKind::MalformedData`] if `value` has no valid encoding.
    fn encode(value: Self::Element, bytes: &mut [u8]) -> Result<(), IoError>;
    /// Reads one value from `bytes`, which has exactly `ID.wire_width` bytes.
    ///
    /// # Errors
    /// [`IoErrorKind::MalformedData`] if `bytes` is not a valid encoding.
    fn decode(bytes: &[u8]) -> Result<Self::Element, IoError>;
}

/// Work done by one tensor encode or decode. Staging bytes exclude the tensor's own storage and
/// buffers owned by the stream.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct StreamStats {
    /// Elements processed.
    pub elements: usize,
    /// Encoded payload bytes processed.
    pub wire_bytes: usize,
    /// Native address extent of the tensor data.
    pub native_bytes: usize,
    /// Peak bytes of wire and typed conversion staging.
    pub peak_staging_bytes: usize,
    /// Elements that went through the codec's typed conversion.
    pub converted_elements: usize,
    /// Native bytes copied directly into or out of tensor storage.
    pub copied_native_bytes: usize,
}

type Encode = fn(&Tensor, &mut dyn Write, Limits) -> Result<StreamStats, IoError>;
type Decode = fn(
    (&Runtime, &[usize], TensorExtent),
    &mut dyn Read,
    Limits,
) -> Result<(Tensor, StreamStats), IoError>;

/// A registered codec: its wire identity, the dtype it serves and its encode and decode
/// callbacks. Obtain one from a [`CodecRegistry`].
pub struct CodecRegistration {
    identity: CodecIdentity,
    dtype: &'static Dtype,
    encode: Encode,
    decode: Decode,
}

impl CodecRegistration {
    #[inline]
    /// Wire identity of the codec.
    pub const fn identity(&self) -> CodecIdentity {
        self.identity
    }

    #[inline]
    /// The dtype this codec serves.
    pub const fn dtype(&self) -> &'static Dtype {
        self.dtype
    }

    /// Encodes the tensor's values in row-major order to `writer`, in chunks of at most
    /// `limits.spec().chunk_bytes`. `(writer, limits)` is the destination and the write limits.
    ///
    /// # Errors
    /// - [`IoErrorKind::Limit`] if the tensor's extent or one element exceeds the limits.
    /// - [`IoErrorKind::Tensor`] if the tensor is not on a host device, does not match this
    ///   registration's dtype or cannot be realized.
    /// - [`IoErrorKind::Io`] if `writer` fails.
    /// - Any error the codec returns.
    pub fn encode(
        &self,
        tensor: &Tensor,
        (writer, limits): (&mut dyn Write, Limits),
    ) -> Result<StreamStats, IoError> {
        (self.encode)(tensor, writer, limits)
    }

    pub(in crate::io) fn decode(
        &self,
        (runtime, shape, extent): (&Runtime, &[usize], TensorExtent),
        (reader, limits): (&mut dyn Read, Limits),
    ) -> Result<(Tensor, StreamStats), IoError> {
        (self.decode)((runtime, shape, extent), reader, limits)
    }
}

impl fmt::Debug for CodecRegistration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodecRegistration")
            .field("identity", &self.identity)
            .field("dtype", &self.dtype.name())
            .finish()
    }
}

/// A set of codecs, looked up by dtype when writing and by serialized name when reading.
///
/// Registrations are explicit: a file never loads code or adds to a registry.
/// [`CodecRegistry::builtins`] holds the built-in dtypes; add codecs for custom dtypes to a
/// registry of your own.
#[derive(Default)]
pub struct CodecRegistry {
    entries: Vec<CodecRegistration>,
}

impl CodecRegistry {
    #[inline]
    /// Creates an empty registry.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Registers codec `C` for its element's dtype.
    ///
    /// # Errors
    /// - [`IoErrorKind::MalformedData`] if `C::ID` has an empty name or version or a zero width.
    /// - [`IoErrorKind::UnsupportedCodec`] if the name or the dtype is already registered.
    pub fn register<C: Codec>(&mut self) -> Result<(), IoError> {
        self.insert::<C>(encode::<C>)
    }

    pub(in crate::io) fn register_builtin<C: Codec>(&mut self) -> Result<(), IoError> {
        self.insert::<C>(encode_builtin::<C>)
    }

    fn insert<C: Codec>(&mut self, encode: Encode) -> Result<(), IoError> {
        let identity = C::ID;
        if identity.name.is_empty() || identity.version.is_empty() || identity.wire_width == 0 {
            return Err(IoError::malformed(
                "codec identity requires name, version and positive wire width",
            ));
        }

        let dtype = C::Element::descriptor();
        if self.entries.iter().any(|entry| {
            entry.identity.name == identity.name || entry.dtype.identity() == dtype.identity()
        }) {
            return Err(IoError::new(
                IoErrorKind::UnsupportedCodec,
                "duplicate or conflicting codec/dtype identity",
            ));
        }

        self.entries.push(CodecRegistration {
            identity,
            dtype,
            encode,
            decode: decode::<C>,
        });
        Ok(())
    }

    /// The process-wide registry of the built-in codecs. It cannot be modified; use
    /// [`CodecRegistry::new`] for a registry with custom codecs.
    pub fn builtins() -> &'static Self {
        static BUILTINS: OnceLock<CodecRegistry> = OnceLock::new();
        BUILTINS.get_or_init(crate::io::builtin::registry)
    }

    pub(in crate::io) fn contains(&self, registration: &CodecRegistration) -> bool {
        self.entries
            .iter()
            .any(|entry| std::ptr::eq(entry, registration))
    }

    /// Finds the codec registered for a dtype.
    ///
    /// # Errors
    /// [`IoErrorKind::UnsupportedCodec`] if no codec is registered for the dtype.
    pub fn for_dtype(&self, identity: DtypeIdentity) -> Result<&CodecRegistration, IoError> {
        self.entries
            .iter()
            .find(|entry| entry.dtype.identity() == identity)
            .ok_or_else(|| {
                IoError::new(
                    IoErrorKind::UnsupportedCodec,
                    "no explicit persistence codec for dtype",
                )
            })
    }

    /// Finds the codec for a serialized `(dtype name, dtype version)` and
    /// `(codec name, codec version, wire width)`.
    ///
    /// # Errors
    /// - [`IoErrorKind::UnsupportedCodec`] if no registration has that dtype and codec name, or
    ///   the wire width differs from the registered one.
    /// - [`IoErrorKind::UnsupportedVersion`] if the dtype or codec version differs from the
    ///   registered one.
    pub fn resolve(
        &self,
        dtype: (&str, &str),
        codec: (&str, &str, usize),
    ) -> Result<&CodecRegistration, IoError> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.dtype.name() == dtype.0 && entry.identity.name == codec.0)
            .ok_or_else(|| {
                IoError::new(IoErrorKind::UnsupportedCodec, "unknown dtype or codec name")
            })?;

        if entry.dtype.version() != dtype.1 || entry.identity.version != codec.1 {
            return Err(IoError::new(
                IoErrorKind::UnsupportedVersion,
                "unsupported dtype or codec version",
            ));
        }

        if entry.identity.wire_width != codec.2 {
            return Err(IoError::new(
                IoErrorKind::UnsupportedCodec,
                "wire width conflicts with registered codec",
            ));
        }

        Ok(entry)
    }
}

impl fmt::Debug for CodecRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodecRegistry")
            .field("entries", &self.entries)
            .finish()
    }
}

fn stats(
    extent: TensorExtent,
    (peak_staging_bytes, converted, copied): (usize, bool, bool),
) -> StreamStats {
    StreamStats {
        elements: extent.elements(),
        wire_bytes: extent.wire_bytes(),
        native_bytes: extent.native_bytes(),
        peak_staging_bytes,
        converted_elements: if converted { extent.elements() } else { 0 },
        copied_native_bytes: if copied { extent.native_bytes() } else { 0 },
    }
}

fn encode_builtin<C: Codec>(
    tensor: &Tensor,
    writer: &mut dyn Write,
    limits: Limits,
) -> Result<StreamStats, IoError> {
    if cfg!(target_endian = "little") && tensor.layout().is_contiguous() {
        let extent =
            limits.tensor_extent(tensor.shape(), (C::Element::descriptor(), C::ID.wire_width))?;

        if C::ID.wire_width > limits.spec().chunk_bytes {
            return Err(exceeded(
                "chunk_bytes",
                limits.spec().chunk_bytes,
                C::ID.wire_width,
            ));
        }
        let host = tensor.host_read::<C::Element>()?;

        // SAFETY: this callback is installed privately only for audited builtins:
        // fixed-width integers/floats, repr(transparent) Bool/halves and repr(C)
        // homogeneous complex pairs. Every byte is initialized, no padding;
        // native little-endian storage matches wire encoding. The lease stays live.
        let bytes = unsafe {
            std::slice::from_raw_parts(host.as_ref().as_ptr().cast::<u8>(), extent.wire_bytes())
        };

        for chunk in bytes.chunks(limits.spec().chunk_bytes) {
            writer.write_all(chunk)?;
        }

        return Ok(stats(extent, (0, false, false)));
    }
    encode::<C>(tensor, writer, limits)
}

#[allow(clippy::chunks_exact_to_as_chunks)] // Associated const lengths require unstable generic const expressions.
fn encode<C: Codec>(
    tensor: &Tensor,
    writer: &mut dyn Write,
    limits: Limits,
) -> Result<StreamStats, IoError> {
    let extent =
        limits.tensor_extent(tensor.shape(), (C::Element::descriptor(), C::ID.wire_width))?;
    let mut elements = tensor.logical_elements::<C::Element>()?;
    let capacity = limits.spec().chunk_bytes / C::ID.wire_width;

    if capacity == 0 {
        return Err(exceeded(
            "chunk_bytes",
            limits.spec().chunk_bytes,
            C::ID.wire_width,
        ));
    }

    let count = capacity.min(extent.elements());
    let mut wire = vec![0u8; count * C::ID.wire_width];
    let mut remaining = extent.elements();
    while remaining != 0 {
        let count = count.min(remaining);
        let bytes = &mut wire[..count * C::ID.wire_width];

        for slot in bytes.chunks_exact_mut(C::ID.wire_width) {
            C::encode(elements.next().expect("checked logical count"), slot)?;
        }

        writer.write_all(bytes)?;
        remaining -= count;
    }

    Ok(stats(extent, (wire.len(), true, false)))
}

#[allow(clippy::chunks_exact_to_as_chunks)] // Associated const lengths require unstable generic const expressions.
fn decode<C: Codec>(
    (runtime, shape, extent): (&Runtime, &[usize], TensorExtent),
    reader: &mut dyn Read,
    limits: Limits,
) -> Result<(Tensor, StreamStats), IoError> {
    let per_element = C::ID
        .wire_width
        .checked_add(size_of::<C::Element>())
        .ok_or_else(|| exceeded("chunk_bytes", limits.spec().chunk_bytes, OVERFLOW))?;

    let capacity = limits.spec().chunk_bytes / per_element;

    if capacity == 0 {
        return Err(exceeded(
            "chunk_bytes",
            limits.spec().chunk_bytes,
            per_element,
        ));
    }

    let count = capacity.min(extent.elements());
    let mut builder = TensorBuilder::<C::Element>::try_new(runtime, shape)?;
    let mut wire = vec![0u8; count * C::ID.wire_width];
    let mut typed = Vec::with_capacity(count);
    let mut remaining = extent.elements();
    while remaining != 0 {
        let count = count.min(remaining);
        let bytes = &mut wire[..count * C::ID.wire_width];

        reader.read_exact(bytes)?;
        typed.clear();
        for slot in bytes.chunks_exact(C::ID.wire_width) {
            typed.push(C::decode(slot)?);
        }

        builder.extend(&typed)?;
        remaining -= count;
    }

    let work = stats(
        extent,
        (
            wire.len() + typed.capacity() * size_of::<C::Element>(),
            true,
            true,
        ),
    );
    Ok((builder.finish()?, work))
}
