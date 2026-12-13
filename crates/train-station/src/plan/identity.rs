//! Canonical streamed identities: one encoder, four sinks.
//!
//! The same field stream feeds a fingerprint, an exact comparison against stored bytes,
//! an owned copy for a cold insertion, or a caller-provided window for a hot key. Warm
//! lookups neither construct an owned key nor clone layouts or a DAG.
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;

use crate::operation::TensorSpec;
use crate::tensor::Layout;

/// Semantic facts of one invocation, in the order [`Identity::invocation`] streams them.
pub(crate) struct InvocationIdentity<'a> {
    pub(crate) operation: crate::operation::OperationIdentity,
    /// A tag naming how the attribute bytes were produced, then those bytes.
    pub(crate) attributes: (u8, &'a [u8]),
    pub(crate) numerics: crate::operation::Numerics,
    pub(crate) inputs: &'a [TensorSpec<&'a Layout>],
    pub(crate) outputs: &'a [TensorSpec<&'a Layout>],
}

/// Marker before a spec that names its dtype and device in full.
const IDENTITY_FULL: u8 = 1;
/// Marker before a spec with the previous spec's dtype and device.
const IDENTITY_SAME: u8 = 0;

/// Streams canonical fields to a hash, exact comparator or cold owned identity.
/// Warm lookup neither constructs an owned key nor clones layouts or a DAG.
pub(crate) struct Identity<'a> {
    hash: DefaultHasher,
    expected: Option<&'a [u8]>,
    bytes: Option<Vec<u8>>,
    window: Option<&'a mut [u8]>,
    length: usize,
    valid: bool,
}

impl<'a> Identity<'a> {
    /// A fingerprint stream, optionally compared against `expected` or owning its bytes.
    pub(super) fn stream(expected: Option<&'a [u8]>, owned: bool) -> Self {
        Self {
            hash: DefaultHasher::new(),
            expected,
            bytes: owned.then(Vec::new),
            window: None,
            length: 0,
            valid: true,
        }
    }

    /// Streams into `window` with no hashing and no comparison: the caller fingerprints
    /// and compares the finished bytes. A stream longer than the window is invalid.
    #[inline]
    pub(crate) fn windowed(window: &'a mut [u8]) -> Self {
        Self {
            window: Some(window),
            ..Self::stream(None, false)
        }
    }

    /// Streams to the fingerprint only: no key bytes are built.
    #[inline]
    pub(crate) fn hashing() -> Self {
        Self::stream(None, false)
    }

    #[inline]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.hash.finish()
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.length
    }

    #[inline]
    pub(crate) const fn is_valid(&self) -> bool {
        self.valid
    }

    /// The whole stream matched `expected` byte for byte.
    #[inline]
    pub(crate) fn is_exact(&self) -> bool {
        self.valid
            && self
                .expected
                .is_some_and(|bytes| bytes.len() == self.length)
    }

    #[inline]
    pub(crate) fn into_bytes(self) -> Option<Box<[u8]>> {
        self.bytes.filter(|_| self.valid).map(Vec::into_boxed_slice)
    }

    /// The process-independent identity of one operation invocation. It names the
    /// operation and every dtype and device, never a catalog index, so a key built
    /// here means the same thing in every process and runtime.
    pub(crate) fn invocation(&mut self, call: &InvocationIdentity<'_>) {
        self.field(call.operation.name.as_bytes());
        self.field(call.operation.version.as_bytes());
        self.raw(&[call.attributes.0, call.numerics.bits()]);
        self.field(call.attributes.1);
        self.word(call.inputs.len());

        let mut previous = None;
        for spec in call.inputs {
            self.spec_after(*spec, previous);
            previous = Some(*spec);
        }

        self.word(call.outputs.len());
        for spec in call.outputs {
            self.spec_after(*spec, previous);
            previous = Some(*spec);
        }
    }

    #[inline]
    pub(crate) fn field(&mut self, field: &[u8]) {
        let length = (field.len() as u64).to_le_bytes();

        if let Some(window) = &mut self.window {
            let end = self.length.saturating_add(8).saturating_add(field.len());
            match window.get_mut(self.length..end) {
                Some(target) if self.valid => {
                    let (prefix, body) = target.split_at_mut(8);
                    prefix.copy_from_slice(&length);
                    body.copy_from_slice(field);
                    self.length = end;
                }
                _ => self.valid = false,
            }

            return;
        }

        self.raw(&length);
        self.raw(field);
    }

    #[inline]
    pub(crate) fn word(&mut self, word: usize) {
        self.raw(&(word as u64).to_le_bytes());
    }

    pub(crate) fn reject(&mut self) {
        self.valid = false;
    }

    /// Streams already-encoded bytes verbatim.
    #[inline]
    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        let end = self.length.saturating_add(bytes.len());

        if let Some(window) = &mut self.window {
            match window.get_mut(self.length..end) {
                Some(target) if self.valid => {
                    target.copy_from_slice(bytes);
                    self.length = end;
                }
                _ => self.valid = false,
            }
            return;
        }

        if !self.valid || end > 1024 * 1024 {
            self.valid = false;
            return;
        }

        if let Some(expected) = self.expected {
            self.valid &= expected.get(self.length..end) == Some(bytes);
        }
        if self.expected.is_none() {
            self.hash.write(bytes);
        }

        if let Some(owned) = &mut self.bytes {
            owned.extend_from_slice(bytes);
        }

        self.length = end;
    }

    /// Streams only the geometry of `spec`: rank, offset, element stride and every
    /// extent with its signed byte stride. A key that already names the operand dtypes
    /// and devices through a definition identity does not repeat them.
    pub(crate) fn geometry(&mut self, spec: TensorSpec<&Layout>) {
        self.word(spec.rank());
        self.word(spec.layout.byte_offset());
        self.word(spec.layout.element_stride());

        for (&extent, &stride) in spec.shape().iter().zip(spec.layout.byte_strides()) {
            self.word(extent);
            self.raw(&(stride as i64).to_le_bytes());
        }
    }

    /// The shape bucket of [`Self::geometry`]: rank, each extent as `ceil(log2)` and a
    /// coarse layout class.
    pub(crate) fn bucketed_geometry(&mut self, spec: TensorSpec<&Layout>) {
        self.word(spec.rank());
        let broadcast = spec.layout.byte_strides().contains(&0);
        self.word(usize::from(spec.layout.is_contiguous()) | usize::from(broadcast) << 1);

        for &extent in spec.shape() {
            self.word(extent.checked_next_power_of_two().map_or(63, usize::ilog2) as usize);
        }
    }

    /// Streams the shape bucket of `spec`: names and rank, each extent as
    /// `ceil(log2)`, and a coarse layout class instead of offsets and strides. Two
    /// specs of similar size and the same broad layout share a bucket.
    pub(crate) fn bucketed_spec(&mut self, spec: TensorSpec<&Layout>) {
        self.field(spec.dtype.name.as_bytes());
        self.field(spec.dtype.version.as_bytes());
        self.field(spec.device.name.as_bytes());
        self.field(spec.device.version.as_bytes());
        self.field(spec.device.context.as_bytes());

        self.word(spec.rank());
        let broadcast = spec.layout.byte_strides().contains(&0);
        self.word(usize::from(spec.layout.is_contiguous()) | usize::from(broadcast) << 1);

        for &extent in spec.shape() {
            self.word(extent.checked_next_power_of_two().map_or(63, usize::ilog2) as usize);
        }
    }

    /// A spec whose dtype and device identity repeats the previous spec's names them
    /// with one marker byte instead of five strings. The marker keeps the stream
    /// injective: `SAME` is followed by the layout, `FULL` by the names and the layout.
    #[inline]
    pub(crate) fn spec_after(
        &mut self,
        spec: TensorSpec<&Layout>,
        previous: Option<TensorSpec<&Layout>>,
    ) {
        if previous.is_some_and(|before| before.dtype == spec.dtype && before.device == spec.device)
        {
            self.raw(&[IDENTITY_SAME]);
            self.layout_words(spec);
        } else {
            self.raw(&[IDENTITY_FULL]);
            self.spec(spec);
        }
    }

    pub(crate) fn spec(&mut self, spec: TensorSpec<&Layout>) {
        self.field(spec.dtype.name.as_bytes());
        self.field(spec.dtype.version.as_bytes());
        self.field(spec.device.name.as_bytes());
        self.field(spec.device.version.as_bytes());
        self.field(spec.device.context.as_bytes());
        self.word(spec.device.memory_domain as usize);
        self.layout_words(spec);
    }

    #[inline]
    fn layout_words(&mut self, spec: TensorSpec<&Layout>) {
        self.word(spec.rank());
        self.word(spec.layout.byte_offset());
        self.word(spec.layout.element_stride());

        for (&extent, &stride) in spec.shape().iter().zip(spec.layout.byte_strides()) {
            self.word(extent);
            self.raw(&(stride as i64).to_le_bytes());
        }
    }
}
