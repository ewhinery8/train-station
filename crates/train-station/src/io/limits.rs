//! Resource limits for reading and writing, and the checked extent of one tensor.
use crate::io::{IoError, IoErrorKind};
use crate::{Dtype, Layout};

/// The bounds of a [`Limits`] policy. Every boundary is inclusive.
///
/// The defaults are conservative estimates, not format limits; applications that read untrusted
/// data should set their own. Defaults: `rank` 64, `entries` 4096, `name_bytes` 4096,
/// `metadata_bytes` 16 MiB, `tensor_bytes` 256 MiB, `selected_bytes` 256 MiB, `encoded_bytes`
/// 1 GiB, `chunk_bytes` 64 KiB, `depth` 64.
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

impl Default for LimitsSpec {
    fn default() -> Self {
        Self {
            rank: 64,
            entries: 4096,
            name_bytes: 4096,
            metadata_bytes: 16 << 20,
            tensor_bytes: 256 << 20,
            selected_bytes: 256 << 20,
            encoded_bytes: 1 << 30,
            chunk_bytes: 64 << 10,
            depth: 64,
        }
    }
}

/// A validated, immutable resource policy. [`Limits::intersection`] combines a reader's policy
/// with a load context's, keeping the tighter bound of each.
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
        if spec.chunk_bytes == 0
            || [
                spec.metadata_bytes,
                spec.tensor_bytes,
                spec.selected_bytes,
                spec.encoded_bytes,
                spec.chunk_bytes,
                spec.name_bytes,
            ]
            .into_iter()
            .any(|value| value > isize::MAX as usize)
        {
            return Err(limit("invalid byte limit or zero conversion capacity"));
        }

        Ok(Self { spec })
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

    /// Returns the policy that keeps the tighter bound of each field.
    pub fn intersection(self, other: Self) -> Self {
        let left = self.spec;
        let right = other.spec;

        Self {
            spec: LimitsSpec {
                rank: left.rank.min(right.rank),
                entries: left.entries.min(right.entries),
                name_bytes: left.name_bytes.min(right.name_bytes),
                metadata_bytes: left.metadata_bytes.min(right.metadata_bytes),
                tensor_bytes: left.tensor_bytes.min(right.tensor_bytes),
                selected_bytes: left.selected_bytes.min(right.selected_bytes),
                encoded_bytes: left.encoded_bytes.min(right.encoded_bytes),
                chunk_bytes: left.chunk_bytes.min(right.chunk_bytes),
                depth: left.depth.min(right.depth),
            },
        }
    }

    /// Checks a document's encoded size, metadata size and entry count against the limits;
    /// `metadata` is `(metadata_bytes, entries)`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if any of them exceeds its limit.
    pub fn check_document(
        &self,
        encoded_bytes: usize,
        (metadata_bytes, entries): (usize, usize),
    ) -> Result<(), IoError> {
        if encoded_bytes > self.spec.encoded_bytes
            || metadata_bytes > self.spec.metadata_bytes
            || entries > self.spec.entries
        {
            return Err(limit(
                "document extent, metadata or entry count exceeds policy",
            ));
        }
        Ok(())
    }

    /// Checks a decoded name against `name_bytes`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if the name is longer than `name_bytes`.
    pub fn check_name(&self, name: &str) -> Result<(), IoError> {
        if name.len() > self.spec.name_bytes {
            return Err(limit("decoded name exceeds policy"));
        }
        Ok(())
    }

    /// Checks a nesting depth against `depth`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if `depth` is above the limit.
    pub fn check_depth(&self, depth: usize) -> Result<(), IoError> {
        if depth > self.spec.depth {
            return Err(limit("document nesting exceeds policy"));
        }
        Ok(())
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
    ///   extent exceeds `tensor_bytes` or the wire extent exceeds `encoded_bytes`.
    /// - [`IoErrorKind::Tensor`] if the shape's extent overflows.
    pub fn tensor_extent(
        &self,
        shape: &[usize],
        (dtype, wire_width): (&Dtype, usize),
    ) -> Result<TensorExtent, IoError> {
        if shape.len() > self.spec.rank || wire_width == 0 {
            return Err(limit("rank exceeds policy or zero wire width"));
        }

        let layout = Layout::from_shape(shape, dtype.element_stride())?;
        let elements = layout.numel();
        let native_bytes = match layout.address_span() {
            Some((_, end)) => end - dtype.element_stride() + dtype.width(),
            None => 0,
        };

        let wire_bytes = elements
            .checked_mul(wire_width)
            .ok_or_else(|| limit("wire size overflow"))?;

        if native_bytes > self.spec.tensor_bytes || wire_bytes > self.spec.encoded_bytes {
            return Err(limit("tensor native/wire extent exceeds policy"));
        }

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

pub(in crate::io) fn limit(message: &'static str) -> IoError {
    IoError::new(IoErrorKind::Limit, message)
}
