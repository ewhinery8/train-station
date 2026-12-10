//! Load policy: destination runtime, codec registry and limits, and per-load accounting.
use std::io::Read;

use crate::io::limits::limit;
use crate::io::{CodecRegistration, CodecRegistry, IoError, IoErrorKind, Limits, StreamStats};
use crate::{Runtime, Tensor};

/// Immutable CPU destination, explicit codec registry and checked load policy.
pub struct LoadContext<'a> {
    runtime: &'a Runtime,
    registry: &'a CodecRegistry,
    limits: Limits,
}

impl<'a> LoadContext<'a> {
    #[inline]
    /// Uses the destination runtime, built-in codecs and default resource limits.
    pub fn new(runtime: &'a Runtime) -> Self {
        Self {
            runtime,
            registry: CodecRegistry::builtins(),
            limits: Limits::default(),
        }
    }

    #[inline]
    /// Selects the explicit registry used for decoding.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    #[inline]
    /// Sets the resource limits applied to subsequent loads.
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    #[inline]
    /// Resource policy for this load context.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// Registry used to resolve serialized codec identities.
    pub const fn registry(&self) -> &'a CodecRegistry {
        self.registry
    }

    /// One aggregate selected-allocation budget, additionally bounded by admitted reader policy.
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

/// Transactional accounting for all selected entries loaded from one document/archive.
pub struct LoadSession<'a> {
    runtime: &'a Runtime,
    registry: &'a CodecRegistry,
    limits: Limits,
    selected_bytes: usize,
    entries: usize,
}

impl LoadSession<'_> {
    #[inline]
    /// Native bytes committed by successful loads in this session.
    pub const fn selected_bytes(&self) -> usize {
        self.selected_bytes
    }

    #[inline]
    /// Intersection of the context and reader limits.
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    #[inline]
    /// Registry used by this session.
    pub const fn registry(&self) -> &CodecRegistry {
        self.registry
    }

    /// Decodes exactly one declared payload. Extra bytes belong to the enclosing format.
    /// The declared payload length must equal shape × wire width before allocation.
    /// Failure/unwind retires unpublished storage and does not commit aggregate accounting.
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

/// Writer policy bounds auxiliary metadata/index and conversion storage as well as extent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct WriteOptions {
    limits: Limits,
}

impl WriteOptions {
    #[inline]
    /// Creates a writer policy with the supplied checked resource limits.
    pub const fn new(limits: Limits) -> Self {
        Self { limits }
    }

    #[inline]
    /// Resource limits applied by the writer.
    pub const fn limits(self) -> Limits {
        self.limits
    }

    /// Rejects document bytes, metadata bytes or entry counts above the writer limits.
    pub fn check_manifest(
        self,
        encoded_bytes: usize,
        metadata: (usize, usize),
    ) -> Result<(), IoError> {
        self.limits.check_document(encoded_bytes, metadata)
    }
}
