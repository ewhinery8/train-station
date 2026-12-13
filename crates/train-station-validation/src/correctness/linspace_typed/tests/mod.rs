//! The oracle against hand-written rows, its own policy, and the library run through the
//! registry on the same requests (an independent cross-check: the oracle never calls the core).
pub(super) mod faults;
pub(super) mod seeds_tests;

use train_station::ErrorKind;

use super::LinspaceScenario;
use super::oracle::narrowed;
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::Expected;
use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};

pub(super) const NEGATIVE_ZERO: u32 = 0x8000_0000;
pub(super) const MAX: u32 = 0x7f7f_ffff;
pub(super) const NEGATIVE_MAX: u32 = 0xff7f_ffff;
pub(super) const ONE: u32 = 0x3f80_0000;
pub(super) const NEGATIVE_ONE: u32 = 0xbf80_0000;

pub(super) fn scenario(endpoints: (u32, u32), count: u64) -> LinspaceScenario {
    LinspaceScenario::new(endpoints, count).unwrap()
}

/// What the library returns for the scenario's wire, run through the candidate registry.
pub(super) fn library(scenario: &LinspaceScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "linspace",
        version: "1.0.0",
        attributes: &scenario.wire().encode(),
        inputs: &[],
    });

    match result {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

pub(super) fn lanes(scenario: &LinspaceScenario) -> Vec<u32> {
    let Expected::Values { bytes, .. } = &scenario.expected else {
        panic!("{} is an error scenario", scenario.name());
    };

    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|lane| u32::from_le_bytes(*lane))
        .collect()
}

/// Deterministic generator for endpoint and value patterns.
pub(super) fn generator(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11 ^ state << 7
    }
}

#[test]
fn linspace_typed_oracle_matches_hand_written_rows() {
    let rows: [((u32, u32), u64, &[u32]); 12] = [
        ((ONE, ONE), 0, &[]),
        ((NEGATIVE_ZERO, ONE), 1, &[NEGATIVE_ZERO]),
        ((NEGATIVE_ONE, ONE), 2, &[NEGATIVE_ONE, ONE]),
        ((NEGATIVE_ONE, ONE), 3, &[NEGATIVE_ONE, 0, ONE]),
        (
            (0, ONE),
            5,
            &[0, 0x3e80_0000, 0x3f00_0000, 0x3f40_0000, ONE],
        ),
        ((NEGATIVE_MAX, MAX), 3, &[NEGATIVE_MAX, 0, MAX]),
        // Every interior zero is positive, whatever the endpoint signs; endpoints keep theirs.
        ((NEGATIVE_ZERO, 0), 3, &[NEGATIVE_ZERO, 0, 0]),
        ((0, NEGATIVE_ZERO), 3, &[0, 0, NEGATIVE_ZERO]),
        (
            (NEGATIVE_ZERO, NEGATIVE_ZERO),
            3,
            &[NEGATIVE_ZERO, 0, NEGATIVE_ZERO],
        ),
        // Subnormal midpoints (0.5, 1.5 and 2.5 units of 2^-149) round to even once.
        ((0, 1), 3, &[0, 0, 1]),
        ((0, 3), 3, &[0, 2, 3]),
        ((1, 4), 3, &[1, 2, 4]),
    ];

    for (endpoints, count, expected) in rows {
        let scenario = scenario(endpoints, count);
        assert_eq!(lanes(&scenario), expected, "{}", scenario.name());
    }
}

#[test]
fn linspace_typed_policy_orders_endpoint_errors_before_counts() {
    let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN].map(f32::to_bits);
    for bad in nonfinite {
        for count in [0, 1, 2, 3, 1000, 1 << 62, u64::MAX] {
            for endpoints in [(bad, ONE), (ONE, bad), (bad, bad)] {
                assert_eq!(
                    scenario(endpoints, count).expected,
                    Expected::Error(ErrorKind::Shape),
                    "{endpoints:?} {count}"
                );
            }
        }
    }
    for count in [
        1u64 << 62,
        (1 << 62) + 1,
        u64::MAX / 2 + 1,
        u64::MAX - 1,
        u64::MAX,
    ] {
        assert_eq!(
            scenario((NEGATIVE_ONE, ONE), count).expected,
            Expected::Error(ErrorKind::Layout)
        );
        assert_eq!(
            scenario((0, 0), count).expected,
            Expected::Error(ErrorKind::Layout)
        );
    }
}

#[test]
fn linspace_typed_refuses_counts_it_neither_materializes_nor_classes() {
    for count in [(1 << 20) + 1, 1 << 40, (1 << 62) - 1] {
        assert_eq!(
            LinspaceScenario::new((0, ONE), count).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
    assert_eq!(scenario((0, ONE), 1 << 20).expected_error(), None);
}

#[test]
fn linspace_typed_rounding_is_one_nearest_even_rounding_like_the_hardware() {
    let mut next = generator(7);
    let mut checked = 0;
    for _ in 0..200_000 {
        // Magnitudes across the F32 range, the subnormal band and exact ties.
        let exponent = (next() % 280) as i32 - 150;
        let fraction = (next() >> 12) & ((1 << 52) - 1);
        let value = f64::from_bits(
            (u64::from((1023 + exponent) as u32) << 52 | fraction) | (next() & 1) << 63,
        );
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            continue;
        }
        assert_eq!(
            narrowed(value),
            (value as f32).to_bits(),
            "{:#x}",
            value.to_bits()
        );
        // The exact midpoint between adjacent F32 values ties to even.
        let below = f32::from_bits((value as f32).to_bits() & !1);
        let midpoint = (f64::from(below) + f64::from(f32::from_bits(below.to_bits() + 1))) / 2.0;
        if midpoint.is_finite() && midpoint.abs() < f64::from(f32::MAX) {
            assert_eq!(narrowed(midpoint), (midpoint as f32).to_bits());
        }
        checked += 1;
    }
    assert!(checked > 100_000, "{checked}");
}

#[test]
fn linspace_typed_oracle_agrees_with_the_library_bit_for_bit() {
    let mut next = generator(11);
    let specials = [
        0,
        NEGATIVE_ZERO,
        1,
        NEGATIVE_ZERO | 1,
        0x007f_ffff,
        0x0080_0000,
        ONE,
        NEGATIVE_ONE,
        MAX,
        NEGATIVE_MAX,
        0x3eaa_aaab,
        0x4049_0fdb,
    ];
    let mut pairs: Vec<(u32, u32)> = specials
        .iter()
        .flat_map(|&start| specials.iter().map(move |&end| (start, end)))
        .collect();
    for _ in 0..150 {
        let (start, end) = (next() as u32, next() as u32);
        if f32::from_bits(start).is_finite() && f32::from_bits(end).is_finite() {
            pairs.push((start, end));
        }
    }

    let mut judged = 0;
    for (endpoints, count) in pairs
        .iter()
        .flat_map(|&endpoints| [0u64, 1, 2, 3, 4, 7, 100, 1025].map(|count| (endpoints, count)))
    {
        let scenario = scenario(endpoints, count);
        assert!(
            scenario.judge(&library(&scenario)),
            "{} disagrees with the library",
            scenario.name()
        );
        judged += 1;
    }
    assert!(judged > 1500, "{judged}");

    // Larger counts, including one past the parallel threshold and the oracle's bound.
    for (endpoints, count) in [
        ((NEGATIVE_ONE, ONE), 65_537u64),
        ((0x3eaa_aaab, 0x4049_0fdb), 100_003),
        ((NEGATIVE_MAX, MAX), 70_001),
        ((0, 0x0000_0003), 1 << 20),
    ] {
        let scenario = scenario(endpoints, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
    }
}

#[test]
fn linspace_typed_error_scenarios_agree_with_the_library_kinds() {
    let mut judged = 0;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits) {
        for count in [0u64, 1, 2, 1000, u64::MAX] {
            for endpoints in [(bad, ONE), (ONE, bad)] {
                let scenario = scenario(endpoints, count);
                assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
                judged += 1;
            }
        }
    }
    for count in [1u64 << 62, u64::MAX / 2 + 1, u64::MAX] {
        let scenario = scenario((NEGATIVE_ONE, ONE), count);
        assert_eq!(scenario.expected_error(), Some(ErrorKind::Layout));
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
    }
    assert_eq!(judged, 33);
}
