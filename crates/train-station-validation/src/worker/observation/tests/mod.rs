use super::{ObservedOwners, TimedObservation};

fn packet() -> Vec<u8> {
    let mut bytes: Vec<_> = [1u32, 0, 2, 2, 5, 4, 4, 2]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for dtype in [1u32, 0, 1] {
        bytes.extend(dtype.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend((if dtype == 0 { 0u64 } else { 4 }).to_le_bytes());
        if dtype != 0 {
            bytes.extend(0f32.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn mixed_div_floor_observation_decoder_owns_bytes_and_retains_slot_order() {
    let mut bytes = packet();
    let observed = TimedObservation::decode(&bytes).unwrap();
    bytes.fill(255);
    assert_eq!(observed.tensors[0].as_ref().unwrap().bytes, [0; 4]);
    assert!(observed.tensors[1].is_none());
    assert_eq!(observed.tensors[2].as_ref().unwrap().bytes, [0; 4]);
    assert!(!observed.owners.all_retired());
    assert!(
        ObservedOwners {
            after_alias: 0,
            ..observed.owners
        }
        .all_retired()
    );
}

#[test]
fn mixed_div_floor_observation_decoder_refuses_truncation_versions_and_bad_tensors() {
    let bytes = packet();
    for length in 0..bytes.len() {
        assert!(TimedObservation::decode(&bytes[..length]).is_err());
    }
    for (offset, value) in [
        (0, 2u32),
        (4, 2),
        (8, 3),
        (12, 4),
        (16, 8),
        (20, 8),
        (24, 8),
        (28, 4),
        (32, 99),
        (36, u32::MAX),
        (40, 8),
        (60, 1),
        (68, 4),
    ] {
        let mut fault = bytes.clone();
        fault[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(TimedObservation::decode(&fault).is_err(), "offset {offset}");
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(TimedObservation::decode(&trailing).is_err());
}

#[test]
fn div_trunc_timed_observation_decoder_preserves_v1_and_checks_v2_leaf_boundary() {
    let legacy = packet();
    let mut bytes = legacy.clone();
    bytes[..4].copy_from_slice(&2u32.to_le_bytes());
    bytes.splice(32..32, 5u32.to_le_bytes());
    let observed = TimedObservation::decode(&bytes).unwrap();
    let old = TimedObservation::decode(&legacy).unwrap();
    assert_eq!(old.owners.after_leaf, None);
    assert_eq!(observed.owners.after_leaf, Some(5));
    assert_eq!(observed.tensors, old.tensors);
    for length in 0..bytes.len() {
        assert!(TimedObservation::decode(&bytes[..length]).is_err());
    }
    for (offset, value) in [(0, 3u32), (32, 8)] {
        let mut wrong = bytes.clone();
        wrong[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(TimedObservation::decode(&wrong).is_err());
    }
    bytes.push(0);
    assert!(TimedObservation::decode(&bytes).is_err());
}
