//! Stable 64-bit digests that key tuning records across processes.
//!
//! A digest only indexes: a record is applicable only when the digests are equal and
//! the exact key bytes compare equal. Nothing here depends on an address, `TypeId`,
//! catalog token or the process-local topology epoch.

use std::fmt;

use crate::kernel::{KernelDescriptor, configuration_versions};
use crate::plan::{GeneratorDescriptor, LoweringDescriptor, layout};
use crate::runtime::{CoreClass, CpuFeatures, HardwareProfile};

/// Bump only when the corresponding digest encoding changes.
const HARDWARE_DIGEST_VERSION: u64 = 1;
const CATALOG_DIGEST_VERSION: u64 = 1;
/// Bump when a tuning trial protocol or record layout changes meaning.
pub(crate) const TIMING_PROTOCOL_VERSION: u64 = 1;
/// Bump when a trial-visible configuration enumeration rule changes.
const PROPOSAL_VERSION: u64 = 1;

/// 64-bit FNV-1a with a fixed offset basis: identical on every host and process.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    pub(crate) const fn new() -> Self {
        Self(Self::OFFSET)
    }

    #[inline]
    pub(crate) const fn byte(self, byte: u8) -> Self {
        Self((self.0 ^ byte as u64).wrapping_mul(Self::PRIME))
    }

    pub(crate) const fn bytes(self, bytes: &[u8]) -> Self {
        let mut hash = self;
        let mut index = 0;

        while index < bytes.len() {
            hash = hash.byte(bytes[index]);
            index += 1;
        }

        hash
    }

    /// Eight little-endian bytes.
    #[inline]
    pub(crate) const fn word(self, value: u64) -> Self {
        self.bytes(&value.to_le_bytes())
    }

    /// A length-delimited string, so adjacent strings cannot merge.
    #[inline]
    pub(crate) const fn text(self, text: &str) -> Self {
        self.word(text.len() as u64).bytes(text.as_bytes())
    }

    /// `None` and `Some(0)` stay distinct.
    #[inline]
    pub(crate) const fn optional(self, value: Option<u64>) -> Self {
        match value {
            Some(value) => self.byte(1).word(value),
            None => self.byte(0),
        }
    }

    #[inline]
    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

/// Fingerprint of a finished key: four independent multiply-rotate lanes over 32-byte
/// blocks, the tail in zero-padded words, the length, then a murmur finalizer so every
/// bit of the table index depends on every input bit.
///
/// It only indexes, as [`Fnv1a`] does; the exact key bytes decide a hit. It is a pure
/// function of the bytes, so a key hashed at export, at import or on a hot call agrees
/// however it was produced, and it is identical on every host and process.
pub(crate) fn fold_bytes(bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

    let mut lanes = [
        0x243f_6a88_85a3_08d3u64,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ];

    let (blocks, remainder) = bytes.as_chunks::<32>();
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = (lane.rotate_left(23) ^ u64::from_le_bytes(*word)).wrapping_mul(MULTIPLIER);
        }
    }

    let (words, rest) = remainder.as_chunks::<8>();
    for (lane, word) in lanes.iter_mut().zip(words) {
        *lane = (lane.rotate_left(23) ^ u64::from_le_bytes(*word)).wrapping_mul(MULTIPLIER);
    }

    let mut last = [0u8; 8];
    last[..rest.len()].copy_from_slice(rest);

    let mut hash = (lanes[0].rotate_left(5) ^ u64::from_le_bytes(last)).wrapping_mul(MULTIPLIER)
        ^ lanes[1].rotate_left(16)
        ^ lanes[2].rotate_left(32)
        ^ lanes[3].rotate_left(48)
        ^ bytes.len() as u64;

    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);

    hash ^ (hash >> 33)
}

/// Digest of the hardware facts that decide which configurations are legal and fast.
///
/// Covers ISA bits, the allowed CPU ids, logical, physical and SMT counts, cache
/// groups, core classes, NUMA nodes and the effective worker ceiling. It excludes the
/// process-local topology epoch, so a refresh that finds the same machine keeps it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct HardwareFingerprint(u64);

impl HardwareFingerprint {
    /// Rebuilds a fingerprint from a digest read from exported tuning bytes.
    #[inline]
    pub const fn from_digest(digest: u64) -> Self {
        Self(digest)
    }

    /// The digest value, as stored in exported tuning bytes.
    #[inline]
    pub const fn digest(self) -> u64 {
        self.0
    }

    /// Computed once per profile at construction.
    pub(in crate::runtime) fn of(profile: &HardwareProfile) -> Self {
        let mut hash = Fnv1a::new()
            .word(HARDWARE_DIGEST_VERSION)
            .word(feature_bits(profile.cpu_features()))
            .byte(u8::from(profile.cpu_ids_known()))
            .byte(u8::from(profile.topology_known()));
        for cpu in profile.allowed_cpus() {
            hash = hash.word(u64::from(*cpu));
        }
        hash = hash
            .word(u64::from(profile.logical_processor_count()))
            .optional(profile.physical_core_count().map(u64::from))
            .optional(profile.smt_count().map(u64::from));
        for group in profile.cache_groups() {
            hash = hash
                .byte(group.level())
                .optional(group.size_bytes())
                .word(u64::from(group.shared_cpu_count()));
        }

        let mut classes = [0u64; 3];
        for core in profile.cores() {
            classes[match core.core_class() {
                CoreClass::Performance => 0,
                CoreClass::Efficiency => 1,
                CoreClass::Unknown => 2,
            }] += 1;
        }
        hash = hash
            .word(classes[0])
            .word(classes[1])
            .word(classes[2])
            .byte(u8::from(profile.hybrid_core_classes()))
            .byte(u8::from(profile.core_classes_known()));
        for node in profile.numa_nodes() {
            hash = hash.word(u64::from(*node));
        }

        Self(
            hash.optional(profile.worker_limit().map(u64::from))
                .finish(),
        )
    }
}

impl fmt::Display for HardwareFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:016x}", self.0)
    }
}

/// Digest of every installed identity a tuning record's legality depends on.
///
/// Covers kernel, generator and lowering identities and versions, the configuration
/// and packing format versions, the ISA mask the catalog allows and the timing
/// protocol version. A record measured against another revision is foreign.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogRevision(u64);

impl CatalogRevision {
    /// Rebuilds a revision from a digest read from exported tuning bytes.
    #[inline]
    pub const fn from_digest(digest: u64) -> Self {
        Self(digest)
    }

    /// The digest value, as stored in exported tuning bytes.
    #[inline]
    pub const fn digest(self) -> u64 {
        self.0
    }

    /// Computed once when the catalog freezes.
    pub(in crate::runtime) fn of(
        kernels: &[KernelDescriptor],
        plan: (&[GeneratorDescriptor], &[LoweringDescriptor]),
        cpu_features: CpuFeatures,
    ) -> Self {
        let (generators, lowerings) = plan;

        let mut hash = Fnv1a::new()
            .word(CATALOG_DIGEST_VERSION)
            .word(TIMING_PROTOCOL_VERSION)
            .word(PROPOSAL_VERSION)
            .word(feature_bits(cpu_features))
            .bytes(layout::FORMAT);
        for version in configuration_versions() {
            hash = hash.text(version);
        }
        hash = hash.word(kernels.len() as u64);
        for kernel in kernels {
            let operation = kernel.operation();
            let identity = kernel.identity();
            hash = hash
                .text(operation.name)
                .text(operation.version)
                .text(identity.name)
                .text(identity.version)
                .byte(u8::from(kernel.provider().portable_name().is_some()))
                .text(kernel.provider().portable_name().unwrap_or_default())
                .text(kernel.provider().version);
        }
        hash = hash.word(generators.len() as u64);
        for generator in generators {
            let identity = generator.spec.identity;
            let provider = generator.spec.provider;
            hash = hash
                .text(identity.name)
                .text(identity.version)
                .byte(u8::from(provider.portable_name().is_some()))
                .text(provider.portable_name().unwrap_or_default())
                .text(provider.version);
        }
        hash = hash.word(lowerings.len() as u64);
        for lowering in lowerings {
            let identity = lowering.identity();
            let provider = lowering.provider();
            hash = hash
                .text(identity.name)
                .text(identity.version)
                .byte(u8::from(provider.portable_name().is_some()))
                .text(provider.portable_name().unwrap_or_default())
                .text(provider.version);
        }

        Self(hash.finish())
    }
}

impl fmt::Display for CatalogRevision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:016x}", self.0)
    }
}

const fn feature_bits(features: CpuFeatures) -> u64 {
    features.sse2() as u64
        | (features.avx2() as u64) << 1
        | (features.avx512f() as u64) << 2
        | (features.fma() as u64) << 3
}
