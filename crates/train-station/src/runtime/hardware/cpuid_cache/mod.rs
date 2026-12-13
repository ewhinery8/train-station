//! Validation-only CPUID capacities; cache sharing/topology remain independently unknown.

use crate::runtime::hardware::{CacheGroup, HardwareProfile};
use crate::{ErrorKind, TensorError};

/// A deterministic-cache CPUID record for the processor executing the query.
/// `max_addressable_sharers` describes hardware ID capacity, never observed CPU membership.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CpuidCacheFact {
    leaf: u32,
    subleaf: u32,
    kind: u8,
    level: u8,
    size_bytes: u64,
    line_bytes: u32,
    max_addressable_sharers: u32,
}

impl CpuidCacheFact {
    #[inline]
    pub const fn leaf(self) -> u32 {
        self.leaf
    }
    #[inline]
    pub const fn subleaf(self) -> u32 {
        self.subleaf
    }
    /// Architectural cache type: one is data, two instruction, three unified.
    #[inline]
    pub const fn kind(self) -> u8 {
        self.kind
    }
    #[inline]
    pub const fn level(self) -> u8 {
        self.level
    }
    #[inline]
    pub const fn size_bytes(self) -> u64 {
        self.size_bytes
    }
    #[inline]
    pub const fn line_bytes(self) -> u32 {
        self.line_bytes
    }
    #[inline]
    pub const fn max_addressable_sharers(self) -> u32 {
        self.max_addressable_sharers
    }
}

impl HardwareProfile {
    /// Queries only the native Windows/macOS x86 cache-capacity experiment.
    /// Ordinary detection, CPU membership, NUMA and observed sharing are unchanged.
    #[doc(hidden)]
    pub fn detect_cpuid_cache_facts() -> Result<Box<[CpuidCacheFact]>, TensorError> {
        #[cfg(all(
            any(target_os = "windows", target_os = "macos"),
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::__cpuid_count;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::__cpuid_count;

            if !std::is_x86_feature_detected!("sse2") {
                return Err(unsupported(
                    "CPUID cache experiment requires an SSE2-era x86 host",
                ));
            }

            enumerate(|leaf, subleaf| {
                let result = __cpuid_count(leaf, subleaf);
                [result.eax, result.ebx, result.ecx, result.edx]
            })
        }
        #[cfg(not(all(
            any(target_os = "windows", target_os = "macos"),
            any(target_arch = "x86", target_arch = "x86_64")
        )))]
        {
            Err(unsupported(
                "CPUID cache experiment requires native Windows/macOS x86; ordinary platform detection is unchanged",
            ))
        }
    }

    /// Builds an explicit capacity-only trial profile without publishing process facts.
    #[doc(hidden)]
    pub fn detect_cpuid_caches() -> Result<Self, TensorError> {
        let facts = Self::detect_cpuid_cache_facts()?;
        let mut profile = Self::detect();
        profile.cache_groups = capacity_groups(&facts);
        profile.refresh_derived();

        Ok(profile)
    }
}

fn capacity_groups(facts: &[CpuidCacheFact]) -> Box<[CacheGroup]> {
    facts
        .iter()
        .filter(|fact| matches!(fact.kind, 1 | 3))
        .map(|fact| CacheGroup::new(fact.level, Some(fact.size_bytes), 0))
        .collect()
}

fn unsupported(message: &str) -> TensorError {
    TensorError::new(ErrorKind::Catalog, message)
}

#[cfg(any(
    test,
    all(
        any(target_os = "windows", target_os = "macos"),
        any(target_arch = "x86", target_arch = "x86_64")
    )
))]
fn enumerate(
    mut query: impl FnMut(u32, u32) -> [u32; 4],
) -> Result<Box<[CpuidCacheFact]>, TensorError> {
    let basic = query(0, 0);
    let vendor = [basic[1], basic[3], basic[2]]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();

    let leaf = if vendor == b"GenuineIntel" && basic[0] >= 4 {
        4
    } else if vendor == b"AuthenticAMD"
        && query(0x8000_0000, 0)[0] >= 0x8000_001d
        && query(0x8000_0001, 0)[2] & (1 << 22) != 0
    {
        0x8000_001d
    } else {
        return Err(unsupported(
            "CPU lacks its vendor's deterministic cache-capacity leaf",
        ));
    };

    let mut facts = Vec::new();
    for subleaf in 0..32 {
        let raw = query(leaf, subleaf);
        if raw[0] & 31 == 0 {
            return if facts.is_empty() {
                Err(unsupported("CPUID reported no cache-capacity records"))
            } else {
                Ok(facts.into_boxed_slice())
            };
        }

        facts.push(decode(leaf, subleaf, raw)?);
    }

    Err(unsupported(
        "CPUID cache enumeration exceeds the bounded 32-record census",
    ))
}

#[cfg(any(
    test,
    all(
        any(target_os = "windows", target_os = "macos"),
        any(target_arch = "x86", target_arch = "x86_64")
    )
))]
fn decode(leaf: u32, subleaf: u32, raw: [u32; 4]) -> Result<CpuidCacheFact, TensorError> {
    let kind = (raw[0] & 31) as u8;
    let level = ((raw[0] >> 5) & 7) as u8;

    if !matches!(kind, 1..=3) || level == 0 {
        return Err(unsupported("CPUID cache type or level is reserved"));
    }

    let line_bytes = (raw[1] & 0xfff) + 1;
    let partitions = ((raw[1] >> 12) & 0x3ff) + 1;
    let ways = (raw[1] >> 22) + 1;

    let size_bytes = u64::from(line_bytes)
        .checked_mul(u64::from(partitions))
        .and_then(|value| value.checked_mul(u64::from(ways)))
        .and_then(|value| value.checked_mul(u64::from(raw[2]) + 1))
        .ok_or_else(|| unsupported("CPUID cache-capacity arithmetic overflows"))?;

    Ok(CpuidCacheFact {
        leaf,
        subleaf,
        kind,
        level,
        size_bytes,
        line_bytes,
        max_addressable_sharers: ((raw[0] >> 14) & 0xfff) + 1,
    })
}

#[cfg(test)]
mod tests;
