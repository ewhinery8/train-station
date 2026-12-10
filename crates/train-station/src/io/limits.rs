//! Resource limits for decoding and the checked extent of one decoded tensor.
use crate::io::{IoError, IoErrorKind};
use crate::{Dtype, Layout};

/// Finite policy bounds. Defaults are estimates, explicitly adjustable by applications.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LimitsSpec {
    /// Maximum axes per tensor.
    pub rank: usize,
    /// Maximum manifest/archive entries (including unselected entries).
    pub entries: usize,
    /// Maximum decoded UTF-8 bytes per entry name; binary headers also bound metadata keys.
    /// Binary loads apply this to the whole header, including unselected entries.
    pub name_bytes: usize,
    /// Maximum total decoded metadata/header/index bytes per document or archive.
    pub metadata_bytes: usize,
    /// Maximum native address extent per decoded tensor, including dtype stride padding.
    pub tensor_bytes: usize,
    /// Maximum sum of selected decoded native address extents per load session.
    /// Pool class/VM backing charges remain independently bounded by MemoryPolicy.
    pub selected_bytes: usize,
    /// Maximum complete encoded document/archive extent, not bytes reread across passes.
    pub encoded_bytes: usize,
    /// Maximum simultaneous wire and typed conversion storage in bytes, excluding tensors.
    pub chunk_bytes: usize,
    /// Maximum document nesting depth, including application metadata containers.
    /// Binary headers count the root as one, metadata objects as two and tensor arrays as
    /// three; JSON encoded inside metadata strings does not add header depth.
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

/// Checked immutable resource policy; intersect reader and later load policies.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Limits {
    spec: LimitsSpec,
}

impl Limits {
    /// Checks conversion capacity and arithmetic-addressable byte bounds.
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
    /// Checked bounds of this immutable resource policy.
    pub const fn spec(&self) -> LimitsSpec {
        self.spec
    }

    /// Capacity of the buffered reader or writer that carries one conversion chunk.
    #[inline]
    pub(in crate::io) fn buffer_capacity(&self) -> usize {
        self.spec.chunk_bytes.min(64 << 10)
    }

    /// Retains the tighter bound for every reader/load policy dimension.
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

    /// Checks complete encoded bytes, metadata bytes and entry count against policy.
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

    /// Rejects a decoded UTF-8 name longer than the name-byte limit.
    pub fn check_name(&self, name: &str) -> Result<(), IoError> {
        if name.len() > self.spec.name_bytes {
            return Err(limit("decoded name exceeds policy"));
        }
        Ok(())
    }

    /// Rejects document nesting above the depth limit.
    pub fn check_depth(&self, depth: usize) -> Result<(), IoError> {
        if depth > self.spec.depth {
            return Err(limit("document nesting exceeds policy"));
        }
        Ok(())
    }

    /// Checks overflow and a payload range against its admitted complete archive extent.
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

    /// Checks shape, native extent and wire extent against rank and per-tensor limits.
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

/// Checked logical count and native/wire byte extents, cached after shape binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TensorExtent {
    elements: usize,
    native_bytes: usize,
    wire_bytes: usize,
}

impl TensorExtent {
    #[inline]
    /// Logical element count established during shape binding.
    pub const fn elements(self) -> usize {
        self.elements
    }

    #[inline]
    /// Native address extent in bytes, including dtype stride padding.
    pub const fn native_bytes(self) -> usize {
        self.native_bytes
    }

    #[inline]
    /// Canonical wire payload extent in bytes.
    pub const fn wire_bytes(self) -> usize {
        self.wire_bytes
    }
}

pub(in crate::io) fn limit(message: &'static str) -> IoError {
    IoError::new(IoErrorKind::Limit, message)
}
