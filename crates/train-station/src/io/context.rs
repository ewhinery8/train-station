//! Load and write policy: destination runtime, codec registry, limits and per-load accounting.
use std::io::Read;

use crate::io::limits::{OVERFLOW, check, exceeded};
use crate::io::{
    CodecRegistration, CodecRegistry, IoError, IoErrorKind, Limits, ProfileRequirement, StreamStats,
};
use crate::{Runtime, Tensor};

/// How a load runs: the destination runtime (tensors load onto its CPU device), the codec
/// registry that resolves serialized codecs, the read [`Limits`], what a binary archive must
/// declare, and whether a saved `requires_grad` is restored.
///
/// It is the one place to set read limits. The one-call loaders ([`Tensor::load`],
/// [`Tensor::load_json`], [`load_named`](crate::io::load_named)) and
/// [`Archive::open`](crate::io::Archive::open) use the defaults; every `_with` form takes a
/// context. An [`Archive`](crate::io::Archive) is checked against the context it is opened with
/// and again against the context each load is given, so open and load with the same context.
///
/// Every loaded tensor is a fresh leaf without a gradient or history. By default a tensor saved
/// while it required gradients loads requiring them (`torch.load`);
/// [`LoadContext::with_restore_requires_grad`]`(false)` loads every tensor as plain data.
/// Either way, [`Tensor::requires_grad`] changes it afterwards.
pub struct LoadContext<'a> {
    runtime: &'a Runtime,
    registry: &'a CodecRegistry,
    limits: Limits,
    profile: ProfileRequirement,
    require_digests: bool,
    restore_requires_grad: bool,
}

impl<'a> LoadContext<'a> {
    #[inline]
    /// Uses the destination runtime, built-in codecs and the default read limits, accepts both
    /// archive profiles without requiring digests (any digest an entry declares is verified),
    /// and restores a saved `requires_grad`.
    pub fn new(runtime: &'a Runtime) -> Self {
        Self {
            runtime,
            registry: CodecRegistry::builtins(),
            limits: Limits::default(),
            profile: ProfileRequirement::Any,
            require_digests: false,
            restore_requires_grad: true,
        }
    }

    #[inline]
    /// Selects the codec registry used for decoding, in place of the built-in one.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Sets the read limits, in place of [`Limits::default`].
    #[inline]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Requires a binary archive profile. Stripped metadata is detectable only when the profile
    /// is required to be [`ProfileRequirement::TrainStationV1`]. JSON loads ignore it.
    #[inline]
    pub const fn with_required_profile(mut self, profile: ProfileRequirement) -> Self {
        self.profile = profile;
        self
    }

    /// Makes a binary load fail for any selected entry that declares no digest. JSON loads
    /// ignore it.
    #[inline]
    pub const fn with_required_digests(mut self, required: bool) -> Self {
        self.require_digests = required;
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
    /// Read limits of this context.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// The archive profile a binary load requires.
    pub const fn profile_requirement(&self) -> ProfileRequirement {
        self.profile
    }

    #[inline]
    /// Whether every selected binary entry must declare a digest.
    pub const fn digests_required(&self) -> bool {
        self.require_digests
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

    /// Starts a [`LoadSession`] bounded by this context's limits.
    #[inline]
    pub fn session(&self) -> LoadSession<'_> {
        self.session_within(self.limits)
    }

    /// Starts a [`LoadSession`] bounded by `limits`, which a reader derives from this context's.
    #[inline]
    pub(in crate::io) fn session_within(&self, limits: Limits) -> LoadSession<'_> {
        LoadSession {
            runtime: self.runtime,
            registry: self.registry,
            limits,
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
    /// The limits this session checks.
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
    /// The tensor is allocated before its bytes are read. The default limits leave
    /// `tensor_bytes` and `selected_bytes` unbounded because the built-in readers first check
    /// that the source holds `length` bytes; a format built on a session must do the same, or
    /// set those limits.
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
            .ok_or_else(|| {
                exceeded(
                    "selected_bytes",
                    self.limits.spec().selected_bytes,
                    OVERFLOW,
                )
            })?;

        check("selected_bytes", self.limits.spec().selected_bytes, total)?;
        check("entries", self.limits.spec().entries, self.entries + 1)?;

        let result =
            registration.decode((self.runtime, shape, extent), (payload.0, self.limits))?;

        self.selected_bytes = total;
        self.entries += 1;
        Ok(result)
    }
}

/// Resource limits for writing: tensor extent, metadata, header and conversion staging.
///
/// The default is the read policy, [`Limits::default`]: data extents are unbounded, and the header
/// structure stays within what a default reader accepts, so every file written with the defaults
/// reads back with the defaults. Set limits to refuse oversized output before the first byte, or
/// [`Limits::unbounded`] to write headers beyond the read defaults.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WriteOptions {
    limits: Limits,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self::new(Limits::default())
    }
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
