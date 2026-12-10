//! What a tuning session is about, independent of how it is replayed.
//!
//! A subject is one of three things: a single operation call, a tiled region, or a
//! compiled definition's variants. All three describe themselves the same way: a
//! streamed exact key, a coarser shape-bucket key, a residency class, a replay
//! eligibility verdict and the legal candidates for this exact key. The record table,
//! the session engine and the export format see nothing else.

use std::cell::OnceCell;

use crate::plan::Identity;
use crate::runtime::tuning::digest::{TIMING_PROTOCOL_VERSION, fold_bytes};
use crate::runtime::tuning::key::{MAX_KEY_BYTES, collide};
use crate::runtime::tuning::record::Candidate;

use crate::runtime::Runtime;
use crate::runtime::tuning::TuningDecline;

const KEY_VERSION: u8 = 1;
/// Selection objective code: lowest latency.
const OBJECTIVE_LATENCY: u8 = 0;

/// Whether the retained data a subject's analytical choice relies on is in place.
///
/// Only a compiled definition with a retained packed operand has a residency to speak
/// of. A cold context is never tuned: measuring against it would time a pack the next
/// call will not repeat, and the key changes the moment the pack is evicted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum Residency {
    /// The subject retains nothing between calls.
    #[default]
    NotApplicable,
    /// Every retained pack the subject would read is resident.
    Resident,
    /// At least one retained pack is missing.
    Cold,
}

impl Residency {
    #[inline]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::NotApplicable => 0,
            Self::Resident => 1,
            Self::Cold => 2,
        }
    }

    #[inline]
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::NotApplicable),
            1 => Some(Self::Resident),
            _ => None,
        }
    }

    /// Resident when `retained` is `Some(true)`, cold for `Some(false)`.
    #[inline]
    pub(crate) const fn of(retained: Option<bool>) -> Self {
        match retained {
            None => Self::NotApplicable,
            Some(true) => Self::Resident,
            Some(false) => Self::Cold,
        }
    }
}

/// Which subject family a key names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Kind {
    Operation = 0,
    Tiled = 1,
    Variants = 2,
}

/// The key words every subject shares after its own semantic identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Frame {
    pub(crate) residency: Residency,
    pub(crate) worker_limit: u32,
    pub(crate) preferred_numa: Option<u32>,
}

impl Frame {
    #[inline]
    pub(crate) fn begin(identity: &mut Identity<'_>, kind: Kind) {
        identity.raw(&[KEY_VERSION, kind as u8]);
    }

    /// Residency, objective and timing protocol, then the NUMA preference (the node plus
    /// one, so that no preference stays distinct) and the worker limit: fifteen bytes.
    #[inline]
    pub(crate) fn end(self, identity: &mut Identity<'_>) {
        let numa = self.preferred_numa.map_or(0, |node| u64::from(node) + 1);
        let mut tail = [0u8; 15];
        tail[0] = self.residency.code();
        tail[1] = OBJECTIVE_LATENCY;
        tail[2] = TIMING_PROTOCOL_VERSION as u8;
        tail[3..11].copy_from_slice(&numa.to_le_bytes());
        tail[11..].copy_from_slice(&self.worker_limit.to_le_bytes());

        identity.raw(&tail);
    }
}

/// Why no shortlist exists.
#[derive(Debug)]
pub(crate) enum Barren {
    /// A proposed schedule is not replay-safe.
    NotReplayable,
    /// Only the incumbent remains; `omitted` schedules failed replay eligibility or bounds.
    NoCandidates { omitted: usize },
}

/// How a subject's candidates are ordered before the shortlist bound is applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Order {
    /// By the analytical cost estimate, the incumbent's serial schedule second.
    Analytical,
    /// As the subject listed them: the incumbent, then the reference, then the rest.
    Given,
}

/// Every legal candidate of one exact key, in enumeration order.
pub(crate) struct Proposed {
    pub(crate) candidates: Vec<Candidate>,
    /// Position of the analytical incumbent in `candidates`.
    pub(crate) incumbent: usize,
    pub(crate) omitted: usize,
    pub(crate) order: Order,
}

/// The tuning contract of a replayable workload.
pub(crate) trait Subject {
    fn runtime(&self) -> &Runtime;

    /// Why this exact call may never be replayed, or `None`.
    fn ineligible(&self, incumbent: &Candidate) -> Option<TuningDecline>;

    /// Whether the retained data the analytical choice relies on is in place.
    fn residency(&self) -> Residency;

    /// Streams the exact key. A call encodes it once, into [`KeyCache`].
    fn encode(&self, identity: &mut Identity<'_>);

    /// Where this subject keeps its encoded key for the rest of the call.
    fn key_cache(&self) -> &KeyCache;

    /// Streams the coarse shape-bucket key: each extent as `ceil(log2)` and a layout
    /// class, no offsets, strides or residency.
    fn bucket(&self, identity: &mut Identity<'_>);

    /// Every legal candidate for this exact key, the incumbent among them.
    fn proposals(&self, incumbent: Candidate) -> Result<Proposed, Barren>;
}

/// A finished exact key in inline storage, with its fingerprint.
pub(crate) struct KeyBytes {
    bytes: [u8; MAX_KEY_BYTES],
    length: usize,
    fingerprint: u64,
}

impl KeyBytes {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// The exact key of one subject, encoded at most once: the fingerprint, the compare
/// against a record and an owned copy for a session all read the same bytes, so a hot
/// hit streams the encoder once and compares with one `memcmp`.
pub(crate) struct KeyCache(OnceCell<Option<KeyBytes>>);

impl KeyCache {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self(OnceCell::new())
    }
}

impl Default for KeyCache {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl dyn Subject + '_ {
    /// The encoded key, or `None` when it is over the length limit.
    #[inline]
    pub(crate) fn key(&self) -> Option<&KeyBytes> {
        self.key_cache()
            .0
            .get_or_init(|| {
                let mut bytes = [0u8; MAX_KEY_BYTES];
                let mut identity = Identity::windowed(&mut bytes);
                self.encode(&mut identity);
                let (length, valid) = (identity.len(), identity.is_valid());
                valid.then(|| KeyBytes {
                    bytes,
                    length,
                    fingerprint: collide(fold_bytes(&bytes[..length])),
                })
            })
            .as_ref()
    }

    /// The fingerprint, or `None` when the key is over the length limit.
    #[inline]
    pub(crate) fn fingerprint(&self) -> Option<u64> {
        self.key().map(|key| key.fingerprint)
    }

    /// True when `bytes` is exactly this key.
    #[inline]
    pub(crate) fn matches(&self, bytes: &[u8]) -> bool {
        self.key().is_some_and(|key| key.as_slice() == bytes)
    }

    /// The owned key bytes and their fingerprint, built once per session.
    pub(crate) fn owned(&self) -> Option<(u64, Box<[u8]>)> {
        self.key()
            .map(|key| (key.fingerprint, Box::from(key.as_slice())))
    }

    /// The shape-bucket fingerprint.
    pub(crate) fn bucket_fingerprint(&self) -> u64 {
        let mut identity = Identity::hashing();
        self.bucket(&mut identity);
        identity.fingerprint()
    }
}

/// The fingerprint of key bytes read back from an export.
pub(crate) fn fingerprint_of(bytes: &[u8]) -> u64 {
    collide(fold_bytes(bytes))
}
