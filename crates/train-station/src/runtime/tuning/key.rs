//! The exact identity of one tunable invocation, streamed rather than built.
//!
//! A hot call hashes the key once and, on a fingerprint match, compares it against the
//! record's bytes in a second pass; nothing is allocated. Owned key bytes exist only
//! once a key has earned a session. Operation, dtype and device are named by their
//! stable identities, never by a catalog index, so a key means the same thing in
//! every process.

use std::any::Any;

use crate::kernel::KernelSignature;
use crate::operation::{OperationIdentity, OperationKey};
use crate::ops::Matmul;
use crate::plan::{Identity, InvocationIdentity};
use crate::runtime::tuning::subject::{Frame, Kind};
use crate::runtime::tuning::{Call, Residency};

/// Longest key a record may own.
pub(crate) const MAX_KEY_BYTES: usize = 1024;

/// How the attribute bytes of a key were produced.
const TAG_UNIT: u8 = 0;
const TAG_MATMUL: u8 = 1;
const TAG_WORD: u8 = 2;
const TAG_OPERATION: u8 = 3;

/// The attribute part of a key.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum AttributeKey<'a> {
    Unit,
    Matmul(u8),
    Word(usize),
    /// The operation's own canonical key. Costs the operation one small allocation.
    Operation(&'a [u8]),
}

impl AttributeKey<'_> {
    /// Classifies inline attributes. `None` means the attributes are shared and the
    /// caller must supply the operation key.
    #[inline]
    pub(crate) fn inline(attributes: &dyn Any) -> Option<Self> {
        if attributes.is::<()>() {
            Some(Self::Unit)
        } else if let Some(matmul) = attributes.downcast_ref::<Matmul>() {
            Some(Self::Matmul(matmul.bits()))
        } else {
            attributes
                .downcast_ref::<usize>()
                .map(|word| Self::Word(*word))
        }
    }
}

/// Everything a record key depends on besides the table-level hardware and catalog.
pub(crate) struct KeyFacts<'a> {
    pub(crate) operation: OperationIdentity,
    pub(crate) attributes: AttributeKey<'a>,
    pub(crate) signature: KernelSignature<'a>,
    pub(crate) worker_limit: u32,
    pub(crate) preferred_numa: Option<u32>,
}

impl KeyFacts<'_> {
    /// Streams the key. The hash pass and the compare pass call this same encoder.
    pub(crate) fn encode(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Operation);
        let mut inline = [0u8; 8];

        let (tag, bytes): (u8, &[u8]) = match self.attributes {
            AttributeKey::Unit => (TAG_UNIT, &[]),
            AttributeKey::Matmul(bits) => {
                inline[0] = bits;
                (TAG_MATMUL, &inline[..1])
            }
            AttributeKey::Word(word) => {
                inline = (word as u64).to_le_bytes();
                (TAG_WORD, &inline)
            }
            AttributeKey::Operation(bytes) => (TAG_OPERATION, bytes),
        };

        identity.invocation(&InvocationIdentity {
            operation: self.operation,
            attributes: (tag, bytes),
            numerics: self.signature.numerics,
            inputs: self.signature.inputs,
            outputs: self.signature.outputs,
        });

        Frame {
            residency: Residency::NotApplicable,
            worker_limit: self.worker_limit,
            preferred_numa: self.preferred_numa,
        }
        .end(identity);
    }

    /// Streams the shape bucket: the operation and its attributes, then every spec
    /// with extents as `ceil(log2)` and a layout class.
    pub(crate) fn encode_bucket(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Operation);
        identity.field(self.operation.name.as_bytes());
        identity.field(self.operation.version.as_bytes());

        match self.attributes {
            AttributeKey::Unit => identity.word(usize::from(TAG_UNIT)),
            AttributeKey::Matmul(bits) => {
                identity.word(usize::from(TAG_MATMUL) | usize::from(bits) << 8)
            }
            AttributeKey::Word(word) => {
                identity.word(usize::from(TAG_WORD));
                identity.word(word);
            }
            AttributeKey::Operation(bytes) => {
                identity.word(usize::from(TAG_OPERATION));
                identity.field(bytes);
            }
        }

        identity.word(usize::from(self.signature.numerics.bits()));
        for spec in self.signature.inputs {
            identity.bucketed_spec(*spec);
        }
        for spec in self.signature.outputs {
            identity.bucketed_spec(*spec);
        }
        identity.word(self.worker_limit as usize);
    }
}

/// Fingerprint forced to one value so tests can prove the exact bytes decide a hit.
#[cfg(test)]
pub(crate) static FORCE_COLLISION: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(super) fn collide(fingerprint: u64) -> u64 {
    if FORCE_COLLISION.load(std::sync::atomic::Ordering::Relaxed) {
        0
    } else {
        fingerprint
    }
}

#[cfg(not(test))]
#[inline]
pub(super) const fn collide(fingerprint: u64) -> u64 {
    fingerprint
}

/// The attribute part of a call's key. Shared attributes borrow the operation's own
/// key from `shared`; `None` means the operation has no replayable semantic snapshot.
pub(crate) fn attribute_key<'k>(
    call: &Call<'_>,
    shared: &'k mut Option<OperationKey>,
) -> Option<AttributeKey<'k>> {
    if let Some(inline) = AttributeKey::inline(call.attributes) {
        return Some(inline);
    }

    *shared = call.descriptor.key(call.attributes).ok().flatten();
    shared
        .as_ref()
        .map(|key| AttributeKey::Operation(key.as_bytes()))
}

impl<'a> KeyFacts<'a> {
    pub(crate) fn of(call: &Call<'a>, attributes: AttributeKey<'a>) -> Self {
        Self {
            operation: call.descriptor.identity(),
            attributes,
            signature: call.signature,
            worker_limit: call.worker_limit,
            preferred_numa: call.runtime.preferred_numa(),
        }
    }
}
