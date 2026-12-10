use super::{capacity_groups, decode, enumerate};
use crate::runtime::hardware::HardwareProfile;

fn vendor(name: &[u8; 12], maximum: u32) -> [u32; 4] {
    [
        maximum,
        u32::from_le_bytes(name[..4].try_into().unwrap()),
        u32::from_le_bytes(name[8..].try_into().unwrap()),
        u32::from_le_bytes(name[4..8].try_into().unwrap()),
    ]
}

#[test]
fn cpuid_capacity_records_preserve_geometry_and_do_not_invent_observed_sharing() {
    let fact = decode(4, 0, [3 | (2 << 5) | (15 << 14), 63 | (7 << 22), 511, 0]).unwrap();
    assert_eq!(
        (fact.leaf(), fact.subleaf(), fact.kind(), fact.level()),
        (4, 0, 3, 2)
    );
    assert_eq!(
        (
            fact.size_bytes(),
            fact.line_bytes(),
            fact.max_addressable_sharers()
        ),
        (256 << 10, 64, 16)
    );

    let groups = capacity_groups(&[fact]);
    assert_eq!(groups[0].size_bytes(), Some(256 << 10));
    assert_eq!(groups[0].shared_cpu_count(), 0);

    assert!(decode(4, 0, [0x61, u32::MAX, u32::MAX, 0]).is_err());
    assert!(decode(4, 0, [0x64, 0, 0, 0]).is_err());
    assert!(decode(4, 0, [1, 0, 0, 0]).is_err());
}

#[test]
fn cpuid_enumeration_gates_vendor_maximum_leaf_and_amd_feature_before_cache_queries() {
    for (vendor_name, leaf, maximum) in [(b"GenuineIntel", 4, 4), (b"AuthenticAMD", 0x8000_001d, 1)]
    {
        let mut calls = Vec::new();
        let facts = enumerate(|function, subleaf| {
            calls.push((function, subleaf));
            match (function, subleaf) {
                (0, 0) => vendor(vendor_name, maximum),
                (0x8000_0000, 0) => [0x8000_001d, 0, 0, 0],
                (0x8000_0001, 0) => [0, 0, 1 << 22, 0],
                (function, 0) if function == leaf => [1 | (1 << 5), 63 | (7 << 22), 63, 0],
                (function, 1) if function == leaf => [0; 4],
                _ => panic!("unsupported CPUID query"),
            }
        })
        .unwrap();

        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].size_bytes(), 32 << 10);
        assert_eq!(calls.last(), Some(&(leaf, 1)));
    }

    for root in [vendor(b"GenuineIntel", 3), vendor(b"UnknownBrand", 4)] {
        assert!(
            enumerate(|leaf, _| {
                assert_eq!(leaf, 0);
                root
            })
            .is_err()
        );
    }

    let mut queries = Vec::new();
    assert!(
        enumerate(|leaf, _| {
            queries.push(leaf);
            match leaf {
                0 => vendor(b"AuthenticAMD", 1),
                0x8000_0000 => [0x8000_001d, 0, 0, 0],
                0x8000_0001 => [0; 4],
                _ => panic!("unavailable AMD cache leaf queried"),
            }
        })
        .is_err()
    );

    assert!(!queries.contains(&0x8000_001d));
}

#[test]
fn cpuid_unknown_sharing_changes_no_worker_classes_or_ordinary_platform_profile() {
    let mut profile = HardwareProfile::detect();
    let expected = profile.worker_classes();
    let original = profile.cache_groups().to_vec();

    let fact = decode(4, 0, [3 | (3 << 5) | (127 << 14), 63 | (15 << 22), 8191, 0]).unwrap();
    profile.cache_groups = capacity_groups(&[fact]);
    profile.refresh_derived();

    let mut without = profile.clone();
    without.cache_groups = Box::new([]);
    without.refresh_derived();
    assert_eq!(profile.worker_classes(), without.worker_classes());

    let untouched = HardwareProfile::detect();
    assert_eq!(untouched.cache_groups(), original);
    assert_eq!(untouched.worker_classes(), expected);

    #[cfg(not(all(
        any(target_os = "windows", target_os = "macos"),
        any(target_arch = "x86", target_arch = "x86_64")
    )))]
    assert!(
        HardwareProfile::detect_cpuid_caches()
            .unwrap_err()
            .to_string()
            .contains("native Windows/macOS x86")
    );
}
