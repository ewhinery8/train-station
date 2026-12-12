//! Load and write policy: destination runtime, codec registry, limits and per-load accounting.
use std::io::Read;

use crate::io::limits::limit;
use crate::io::{CodecRegistration, CodecRegistry, IoError, IoErrorKind, Limits, StreamStats};
use crate::{Runtime, Tensor};

/// Where and how a load runs: the destination runtime (tensors load onto its CPU device), the
/// codec registry that resolves serialized codecs, the resource [`Limits`] and whether a saved
/// `requires_grad` is restored.
///
/// Every loaded tensor is a fresh leaf without a gradient or history. By default a tensor saved
/// while it required gradients loads requiring them (`torch.load`);
/// [`LoadContext::with_restore_requires_grad`]`(false)` loads every tensor as plain data.
/// Either way, [`Tensor::requires_grad`] changes it afterwards.
pub struct LoadContext<'a> {
    runtime: &'a Runtime,
    registry: &'a CodecRegistry,
    limits: Limits,
    restore_requires_grad: bool,
}

impl<'a> LoadContext<'a> {
    #[inline]
    /// Uses the destination runtime, built-in codecs and default resource limits, and restores
    /// a saved `requires_grad`.
    pub fn new(runtime: &'a Runtime) -> Self {
        Self {
            runtime,
            registry: CodecRegistry::builtins(),
            limits: Limits::default(),
            restore_requires_grad: true,
        }
    }

    #[inline]
    /// Selects the codec registry used for decoding, in place of the built-in one.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    #[inline]
    /// Sets the resource limits applied to loads through this context.
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Selects whether a tensor saved while it required gradients loads requiring them (the
    /// default, as `torch.load`) or as plain data. The file is validated the same way either
    /// way.
    #[inline]
    pub const fn with_restore_requires_grad(mut self, restore: bool) -> Self {
        self.restore_requires_grad = restore;
        self
    }

    #[inline]
    /// Resource limits of this context.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// Codec registry used to resolve serialized codec identities.
    pub const fn registry(&self) -> &'a CodecRegistry {
        self.registry
    }

    #[inline]
    /// Whether a saved `requires_grad` is restored.
    pub const fn restores_requires_grad(&self) -> bool {
        self.restore_requires_grad
    }

    /// Marks a freshly decoded tensor as a requires-grad leaf when the file saved it that way and
    /// this context restores the flag.
    pub(in crate::io) fn restore(
        &self,
        tensor: Tensor,
        requires_grad: bool,
    ) -> Result<Tensor, IoError> {
        if requires_grad && self.restore_requires_grad {
            return Ok(tensor.requires_grad(true)?);
        }

        Ok(tensor)
    }

    /// Starts a [`LoadSession`] bounded by this context's limits intersected with
    /// `reader_limits`.
    #[inline]
    pub fn session(&self, reader_limits: Limits) -> LoadSession<'_> {
        LoadSession {
            runtime: self.runtime,
            registry: self.registry,
            limits: self.limits.intersection(reader_limits),
            selected_bytes: 0,
            entries: 0,
        }
    }
}

/// Accounting for the entries loaded from one document or archive: the total native bytes and
/// the entry count stay within the session's limits.
pub struct LoadSession<'a> {
    runtime: &'a Runtime,
    registry: &'a CodecRegistry,
    limits: Limits,
    selected_bytes: usize,
    entries: usize,
}

impl LoadSession<'_> {
    #[inline]
    /// Native bytes of the tensors loaded successfully in this session.
    pub const fn selected_bytes(&self) -> usize {
        self.selected_bytes
    }

    #[inline]
    /// The context's limits intersected with the reader's.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// Codec registry used by this session.
    pub const fn registry(&self) -> &CodecRegistry {
        self.registry
    }

    /// Decodes one tensor of `shape` with `registration` from the next `length` bytes of the
    /// reader, where `payload` is `(reader, length)`. Bytes beyond `length` belong to the
    /// enclosing format and are not read. A failed load leaves the session's accounting
    /// unchanged.
    ///
    /// # Errors
    /// - [`IoErrorKind::UnsupportedCodec`] if `registration` is not from this session's
    ///   registry.
    /// - [`IoErrorKind::Limit`] if the tensor's extent, the session's selected bytes or its
    ///   entry count exceed the limits.
    /// - [`IoErrorKind::MalformedData`] if `length` differs from the shape times the codec's
    ///   wire width, or the codec rejects the bytes.
    /// - [`IoErrorKind::Io`] if the reader fails or ends early.
    /// - [`IoErrorKind::Tensor`] if the tensor cannot be built.
    pub fn load(
        &mut self,
        (registration, shape): (&CodecRegistration, &[usize]),
        payload: (&mut dyn Read, usize),
    ) -> Result<(Tensor, StreamStats), IoError> {
        if !self.registry.contains(registration) {
            return Err(IoError::new(
                IoErrorKind::UnsupportedCodec,
                "codec is not registered in the load context",
            ));
        }

        let extent = self.limits.tensor_extent(
            shape,
            (registration.dtype(), registration.identity().wire_width),
        )?;

        if payload.1 != extent.wire_bytes() {
            return Err(IoError::malformed(
                "payload length does not match shape and codec",
            ));
        }

        let total = self
            .selected_bytes
            .checked_add(extent.native_bytes())
            .ok_or_else(|| limit("selected byte total overflow"))?;

        if total > self.limits.spec().selected_bytes || self.entries >= self.limits.spec().entries {
            return Err(limit(
                "selected native allocation or entry count exceeds policy",
            ));
        }

        let result =
            registration.decode((self.runtime, shape, extent), (payload.0, self.limits))?;

        self.selected_bytes = total;
        self.entries += 1;
        Ok(result)
    }
}

/// Resource limits for writing: tensor extent, metadata, header and conversion staging.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct WriteOptions {
    limits: Limits,
}

impl WriteOptions {
    #[inline]
    /// Creates write options with the supplied limits.
    pub const fn new(limits: Limits) -> Self {
        Self { limits }
    }

    #[inline]
    /// Resource limits applied by the writer.
    pub const fn limits(self) -> Limits {
        self.limits
    }

    /// Checks a document's encoded size, metadata size and entry count against the writer
    /// limits; `metadata` is `(metadata_bytes, entries)`.
    ///
    /// # Errors
    /// [`IoErrorKind::Limit`] if any of them exceeds its limit.
    pub fn check_manifest(
        self,
        encoded_bytes: usize,
        metadata: (usize, usize),
    ) -> Result<(), IoError> {
        self.limits.check_document(encoded_bytes, metadata)
    }
}
