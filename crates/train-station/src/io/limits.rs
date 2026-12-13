//! Resource limits for reading and writing, and the checked extent of one tensor.
use std::fmt;

use crate::Dtype;
use crate::io::{IoError, IoErrorKind};
use crate::tensor::Layout;

/// The bounds of a [`Limits`] policy. Every boundary is inclusive.
///
/// [`LimitsSpec::default`] is the read policy. It bounds what a file can make the reader
/// allocate beyond its own bytes: `rank` 64, `entries` 65,536, `name_bytes` 4096,
/// `metadata_bytes` 16 MiB, `depth` 64 and `chunk_bytes` 64 KiB of conversion staging. The data
/// extents `tensor_bytes`, `selected_bytes` and `encoded_bytes` are unbounded, because a reader
/// admits a payload only after checking that the file holds all of its bytes, so tensor
/// allocation stays proportional to the file's length. Set them to cap the memory one load may
/// use. Writes use the same policy by default, so a default write always reads back.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LimitsSpec {
    /// Maximum axes per tensor.
    pub rank: usize,
    /// Maximum entries per document or archive, including entries that are not selected.
    pub entries: usize,
    /// Maximum decoded UTF-8 bytes per name. Binary archives also apply it to metadata keys and,
    /// on load, to every name in the header, including entries that are not selected.
    pub name_bytes: usize,
    /// Maximum total decoded metadata and header bytes per document or archive.
    pub metadata_bytes: usize,
    /// Maximum native address extent in bytes per tensor, including dtype stride padding.
    pub tensor_bytes: usize,
    /// Maximum sum of the native address extents of the tensors loaded in one session. Memory
    /// pool charges are bounded separately by the runtime's memory policy.
    pub selected_bytes: usize,
    /// Maximum encoded size of a whole document or archive. Bytes reread by a second pass are
    /// not counted again.
    pub encoded_bytes: usize,
    /// Maximum bytes of wire and typed conversion staging held at once, excluding the tensors
    /// themselves.
    pub chunk_bytes: usize,
    /// Maximum nesting depth, including application metadata containers. A binary header counts
    /// its root as one, metadata objects as two and tensor arrays as three; JSON text inside a
    /// metadata string adds no depth.
    pub depth: usize,
}

/// The largest byte limit [`Limits::try_new`] accepts; a byte limit at this value is unbounded.
const UNBOUNDED_BYTES: usize = isize::MAX as usize;

/// Conversion staging of the default policies.
const DEFAULT_CHUNK_BYTES: usize = 64 << 10;

impl Default for LimitsSpec {
    fn default() -> Self {
        Self {
            rank: 64,
            entries: 1 << 16,
            name_bytes: 4096,
            metadata_bytes: 16 << 20,
            tensor_bytes: UNBOUNDED_BYTES,
            selected_bytes: UNBOUNDED_BYTES,
            encoded_bytes: UNBOUNDED_BYTES,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            depth: 64,
        }
    }
}

impl LimitsSpec {
    /// Every bound at its maximum, with the default 64 KiB of conversion staging: a read policy
    /// for files from a trusted source, and a write policy for headers beyond the read defaults.
    #[inline]
    pub const fn unbounded() -> Self {
        Self {
            rank: usize::MAX,
            entries: usize::MAX,
            name_bytes: UNBOUNDED_BYTES,
            metadata_bytes: UNBOUNDED_BYTES,
            tensor_bytes: UNBOUNDED_BYTES,
            selected_bytes: UNBOUNDED_BYTES,
            encoded_bytes: UNBOUNDED_BYTES,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            depth: usize::MAX,
        }
    }
}

/// A validated, immutable resource policy. The default is the read policy of
/// [`LimitsSpec::default`].
///
/// A limit error names the limit and gives both values, for example
/// `selected_bytes limit 268435456 exceeded: 335544320`. A streamed count that stops at the
/// first excess reports the lower bound it reached, `at least ...`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Limits {
    spec: LimitsSpec,
}

impl Limits {
    /// Validates `spec` and wraps it.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if `chunk_bytes` is zero or any byte limit exceeds `isize::MAX`.
    pub fn try_new(spec: LimitsSpec) -> Result<Self, IoError> {
        if spec.chunk_bytes == 0 {
            return Err(IoError::new(
                IoErrorKind::Limit,
                "chunk_bytes limit must be at least 1",
            ));
        }

        for (name, value) in [
            ("metadata_bytes", spec.metadata_bytes),
            ("tensor_bytes", spec.tensor_bytes),
            ("selected_bytes", spec.selected_bytes),
            ("encoded_bytes", spec.encoded_bytes),
            ("chunk_bytes", spec.chunk_bytes),
            ("name_bytes", spec.name_bytes),
        ] {
            if value > UNBOUNDED_BYTES {
                return Err(IoError::new(
                    IoErrorKind::Limit,
                    format!("{name} limit {value} exceeds the maximum {UNBOUNDED_BYTES}"),
                ));
            }
        }

        Ok(Self { spec })
    }

    /// The policy of [`LimitsSpec::unbounded`], for files from a trusted source.
    #[inline]
    pub const fn unbounded() -> Self {
        Self {
            spec: LimitsSpec::unbounded(),
        }
    }

    #[inline]
    /// The bounds of this policy.
    pub const fn spec(&self) -> LimitsSpec {
        self.spec
    }

    /// Capacity of the buffered reader or writer that carries one conversion chunk.
    #[inline]
    pub(in crate::io) fn buffer_capacity(&self) -> usize {
        self.spec.chunk_bytes.min(64 << 10)
    }

    /// Checks a document's encoded size, metadata size and entry count against the limits;
    /// `metadata` is `(metadata_bytes, entries)`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] naming the first of `encoded_bytes`, `metadata_bytes` and
    /// `entries` that is exceeded.
    pub fn check_document(
        &self,
        encoded_bytes: usize,
        (metadata_bytes, entries): (usize, usize),
    ) -> Result<(), IoError> {
        check("encoded_bytes", self.spec.encoded_bytes, encoded_bytes)?;
        check("metadata_bytes", self.spec.metadata_bytes, metadata_bytes)?;
        check("entries", self.spec.entries, entries)
    }

    /// Checks a decoded name against `name_bytes`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if the name is longer than `name_bytes`.
    pub fn check_name(&self, name: &str) -> Result<(), IoError> {
        check("name_bytes", self.spec.name_bytes, name.len())
    }

    /// Checks a nesting depth against `depth`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if `depth` is above the limit.
    pub fn check_depth(&self, depth: usize) -> Result<(), IoError> {
        check("depth", self.spec.depth, depth)
    }

    /// Checks that the payload range `(offset, bytes)` lies within an archive of `extent` bytes.
    ///
    /// # Errors
    /// - [`IoErrorKind::Limit`] if `extent` exceeds `encoded_bytes`.
    /// - [`IoErrorKind::MalformedData`] if the range overflows or ends beyond `extent`.
    pub fn check_range(
        &self,
        (offset, bytes): (usize, usize),
        extent: usize,
    ) -> Result<(), IoError> {
        self.check_document(extent, (0, 0))?;
        if offset.checked_add(bytes).is_none_or(|end| end > extent) {
            return Err(IoError::malformed("payload range outside encoded extent"));
        }
        Ok(())
    }

    /// Computes the element count and byte extents of a tensor of `shape` with the given dtype
    /// and codec wire width, and checks them against the limits.
    ///
    /// # Errors
    /// - [`IoErrorKind::Limit`] if the rank exceeds `rank`, the wire width is zero, the native
    ///   extent exceeds `tensor_bytes` or the wire extent exceeds `encoded_bytes`; the error
    ///   names the limit.
    /// - [`IoErrorKind::Tensor`] if the shape's extent overflows.
    pub fn tensor_extent(
        &self,
        shape: &[usize],
        (dtype, wire_width): (&Dtype, usize),
    ) -> Result<TensorExtent, IoError> {
        check("rank", self.spec.rank, shape.len())?;
        if wire_width == 0 {
            return Err(IoError::new(IoErrorKind::Limit, "codec wire width is zero"));
        }

        let layout = Layout::from_shape(shape, dtype.element_stride())?;
        let elements = layout.numel();
        let native_bytes = match layout.address_span() {
            Some((_, end)) => end - dtype.element_stride() + dtype.width(),
            None => 0,
        };

        let wire_bytes = elements
            .checked_mul(wire_width)
            .ok_or_else(|| exceeded("encoded_bytes", self.spec.encoded_bytes, OVERFLOW))?;

        check("tensor_bytes", self.spec.tensor_bytes, native_bytes)?;
        check("encoded_bytes", self.spec.encoded_bytes, wire_bytes)?;

        Ok(TensorExtent {
            elements,
            native_bytes,
            wire_bytes,
        })
    }
}

/// The element count and the native and wire byte extents of one tensor, as computed by
/// [`Limits::tensor_extent`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TensorExtent {
    elements: usize,
    native_bytes: usize,
    wire_bytes: usize,
}

impl TensorExtent {
    #[inline]
    /// Number of elements.
    pub const fn elements(self) -> usize {
        self.elements
    }

    #[inline]
    /// Native address extent in bytes, including dtype stride padding.
    pub const fn native_bytes(self) -> usize {
        self.native_bytes
    }

    #[inline]
    /// Size of the encoded payload in bytes.
    pub const fn wire_bytes(self) -> usize {
        self.wire_bytes
    }
}

/// The observed value of a size whose computation overflowed.
pub(in crate::io) const OVERFLOW: &str = "the size overflows the address space";

/// The limit error for `name`: `{name} limit {limit} exceeded: {actual}`.
pub(in crate::io) fn exceeded(name: &str, limit: usize, actual: impl fmt::Display) -> IoError {
    IoError::new(
        IoErrorKind::Limit,
        format!("{name} limit {limit} exceeded: {actual}"),
    )
}

/// Fails with [`exceeded`] when `actual` is above `limit`.
pub(in crate::io) fn check(name: &str, limit: usize, actual: usize) -> Result<(), IoError> {
    if actual > limit {
        return Err(exceeded(name, limit, actual));
    }
    Ok(())
}

/// A streamed count stopped at its first excess: the actual value is at least `reached`.
pub(in crate::io) fn at_least(reached: usize) -> String {
    format!("at least {reached}")
}
