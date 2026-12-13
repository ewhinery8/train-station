//! The oracle against literals computed by an independent program, its own policy, and the
//! library run through the registry on the same requests (an independent cross-check: the
//! oracle never calls the core).
pub(super) mod faults;
pub(super) mod judge_tests;
pub(super) mod real_tests;
pub(super) mod seeds_tests;

use train_station::ErrorKind;

use super::UniformScenario;
use super::oracle::{stream_word, sum_overflows};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::Expected;
use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};

pub(super) const NEGATIVE_ZERO: u32 = 0x8000_0000;
pub(super) const MAX: u32 = 0x7f7f_ffff;
pub(super) const NEGATIVE_MAX: u32 = 0xff7f_ffff;
pub(super) const ONE: u32 = 0x3f80_0000;
pub(super) const TWO: u32 = 0x4000_0000;
pub(super) const KEY: (u64, u64) = (23, 7);
pub(super) const UNIT: (u32, u32) = (0, ONE);

pub(super) fn scenario(key: (u64, u64), interval: (u32, u32), count: u64) -> UniformScenario {
    UniformScenario::new(key, interval, count).unwrap()
}

/// What the library returns for the scenario's wire, run through the candidate registry.
pub(super) fn library(scenario: &UniformScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "uniform",
        version: "splitmix-substreams-v1",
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

pub(super) fn lanes(scenario: &UniformScenario) -> Vec<u32> {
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

/// Deterministic generator for key and pattern choices.
pub(super) fn generator(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11 ^ state << 7
    }
}

#[test]
fn uniform_typed_oracle_matches_literal_stream_values_from_an_independent_program() {
    // Words and values computed once by a separate program from the documented stream; seed 0
    // counter 0 starts at the zero word, so the first sample is `loc` itself.
    type Row = ((u64, u64), (u32, u32), [u32; 4]);
    let rows: [Row; 4] = [
        (
            (0, 0),
            UNIT,
            [0x0000_0000, 0x3f62_20a8, 0x3edc_f13c, 0x3cd8_8ba0],
        ),
        (
            KEY,
            UNIT,
            [0x3d13_6bb0, 0x3cb7_4d40, 0x3e1c_0db0, 0x3f5e_53e7],
        ),
        (
            KEY,
            (0xbf80_0000, TWO),
            [0xbf6d_928a, 0xbf74_8b2c, 0xbf31_f928, 0x3f3c_a7ce],
        ),
        (
            (0xdead_beef, 1 << 40),
            (0x4040_0000, 0x3f00_0000),
            [0x4044_1fd1, 0x4055_3633, 0x404f_5071, 0x4040_0ae5],
        ),
    ];

    for (key, interval, expected) in rows {
        let scenario = scenario(key, interval, 4);
        assert_eq!(lanes(&scenario), expected, "{}", scenario.name());
    }
}

#[test]
fn uniform_typed_oracle_publishes_the_exact_ends_for_forced_words() {
    // Found by searching seed 23: the first draws whose top 24 word bits are all zero and all one.
    let (zero_draw, ones_draw) = (4_925_896, 5_200_552);
    assert_eq!(stream_word(23, zero_draw) >> 40, 0);
    assert_eq!(stream_word(23, ones_draw) >> 40, 0xff_ffff);

    assert_eq!(
        lanes(&scenario((23, zero_draw), (0xc020_0000, 0x4080_0000), 1)),
        [(-2.5f32).to_bits()]
    );
    assert_eq!(
        lanes(&scenario((23, ones_draw), UNIT, 1)),
        [(1.0 - 2.0f32.powi(-24)).to_bits()]
    );
    // The tie at 1 + (1 - 2^-24) rounds to 2.0, which is the excluded endpoint, so it is
    // repaired to the next lower value.
    assert_eq!(
        lanes(&scenario((23, ones_draw), (ONE, ONE), 1)),
        [0x3fff_ffff]
    );
}

#[test]
fn uniform_typed_policy_orders_distribution_layout_and_counter_refusals() {
    let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits);
    let counts = [0u64, 1, 1000, 1 << 62, u64::MAX];
    for bad in nonfinite {
        for count in counts {
            for interval in [(bad, ONE), (0, bad), (bad, bad)] {
                assert_eq!(
                    scenario((1, u64::MAX), interval, count).expected,
                    Expected::Error(ErrorKind::Shape),
                    "{interval:?} {count}"
                );
            }
        }
    }
    // A negative scale is refused; negative zero is accepted and publishes `loc`.
    let negative = (-1.0f32).to_bits();
    assert_eq!(
        scenario(KEY, (0, negative), 3).expected,
        Expected::Error(ErrorKind::Shape)
    );
    assert_eq!(lanes(&scenario(KEY, (ONE, NEGATIVE_ZERO), 3)), [ONE; 3]);

    // Layout is next, ahead of the counter rule.
    for count in [1u64 << 62, u64::MAX / 2 + 1, u64::MAX] {
        assert_eq!(
            scenario((1, u64::MAX), UNIT, count).expected,
            Expected::Error(ErrorKind::Layout)
        );
    }
    // The counter rule: the reserved samples must leave the next coordinate representable.
    let count = 1000u64;
    assert!(
        scenario((1, u64::MAX - count), UNIT, count)
            .expected_error()
            .is_none()
    );
    for counter in [u64::MAX - count + 1, u64::MAX] {
        assert_eq!(
            scenario((1, counter), UNIT, count).expected,
            Expected::Error(ErrorKind::Shape),
            "{counter}"
        );
    }
    assert_eq!(
        scenario((1, u64::MAX), UNIT, 1).expected,
        Expected::Error(ErrorKind::Shape)
    );
    // An empty output is never refused by the counter.
    assert!(scenario((1, u64::MAX), UNIT, 0).expected_error().is_none());
    // A large count refused before any value exists is judged without materializing it.
    assert_eq!(
        scenario((1, u64::MAX - 5), UNIT, 1 << 40).expected,
        Expected::Error(ErrorKind::Shape)
    );
}

#[test]
fn uniform_typed_refuses_counts_it_neither_materializes_nor_classes() {
    for count in [(1 << 20) + 1, 1 << 40, (1 << 62) - 1] {
        assert_eq!(
            UniformScenario::new(KEY, UNIT, count).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
    assert_eq!(scenario(KEY, UNIT, 1 << 20).expected_error(), None);
}

#[test]
fn uniform_typed_endpoint_sum_policy_matches_the_pinned_rows() {
    let half_max = 0x7eff_ffff;
    let three_e38 = 3.0e38f32.to_bits();
    for (loc, scale, refused) in [
        (MAX, MAX, true),
        (MAX, half_max, true),
        (half_max, MAX, true),
        (MAX, three_e38, true),
        (MAX, ONE, false),
        (MAX, 0, false),
        (NEGATIVE_MAX, MAX, false),
        (NEGATIVE_MAX, ONE, false),
        (half_max, half_max, false),
    ] {
        assert_eq!(
            scenario(KEY, (loc, scale), 3).expected_error().is_some(),
            refused,
            "{loc:08x} {scale:08x}"
        );
    }
}

#[test]
fn uniform_typed_sum_overflow_agrees_with_the_hardware_f32_sum() {
    let mut next = generator(5);
    let mut overflowed = 0;
    let mut checked = 0;
    let specials = [0u32, 1, 0x007f_ffff, ONE, 0x7e80_0000, 0x7efe_ffff, MAX];
    let mut pairs: Vec<(u32, u32)> = specials
        .iter()
        .flat_map(|&loc| specials.iter().map(move |&scale| (loc, scale)))
        .collect();
    for _ in 0..200_000 {
        // Magnitudes concentrated at the top of the range, where the sum can overflow.
        let top = 0x7e00_0000 | (next() as u32 & 0x01ff_ffff);
        let other = if next() & 1 == 0 {
            0x7e00_0000 | (next() as u32 & 0x01ff_ffff)
        } else {
            next() as u32 & 0x7fff_ffff
        };
        pairs.push((top, other));
        pairs.push((other, top));
    }
    for (loc, scale) in pairs {
        let (base, width) = (f32::from_bits(loc), f32::from_bits(scale));
        if !(base.is_finite() && width.is_finite()) {
            continue;
        }
        assert_eq!(
            sum_overflows((loc, scale)),
            !(base + width).is_finite(),
            "{loc:08x} {scale:08x}"
        );
        overflowed += usize::from(!(base + width).is_finite());
        checked += 1;
    }
    assert!(
        checked > 100_000 && overflowed > 20_000,
        "{checked} {overflowed}"
    );
}

fn special_intervals() -> Vec<(u32, u32)> {
    let tiny = 1;
    let patterns = [
        0,
        NEGATIVE_ZERO,
        tiny,
        0x0080_0000,
        0x3f00_0000,
        ONE,
        TWO,
        0xbf80_0000,
        0x4b80_0000,
        0x4c00_0000,
        0x7149_f2ca,
        MAX,
        NEGATIVE_MAX,
    ];

    patterns
        .iter()
        .flat_map(|&loc| patterns.iter().map(move |&scale| (loc, scale)))
        .collect()
}

#[test]
fn uniform_typed_oracle_agrees_with_the_library_bit_for_bit() {
    let keys = [
        KEY,
        (0, 0),
        (u64::MAX, 0),
        (1, u64::MAX - 1_000),
        (23, 4_925_890),
    ];
    let mut judged = 0;
    for interval in special_intervals() {
        for key in keys {
            for count in [0u64, 1, 2, 7, 100] {
                let scenario = scenario(key, interval, count);
                assert!(
                    scenario.judge(&library(&scenario)),
                    "{} disagrees with the library",
                    scenario.name()
                );
                judged += 1;
            }
        }
    }
    assert!(judged > 4000, "{judged}");

    // Counts past the parallel threshold and at the oracle's bound.
    for (key, interval, count) in [
        (KEY, UNIT, 65_537u64),
        ((9, 1 << 40), (0xc020_0000, 0x40a0_0000), 100_003),
        (KEY, (NEGATIVE_MAX, MAX), 70_001),
        ((3, 11), (0x0000_0001, 0x0000_0002), 1 << 20),
    ] {
        let scenario = scenario(key, interval, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
    }
}

#[test]
fn uniform_typed_oracle_agrees_with_the_library_on_random_requests() {
    let mut next = generator(13);
    let mut judged = 0;
    let mut values = 0;
    for _ in 0..400 {
        let (loc, scale) = (next() as u32, next() as u32);
        let key = (next(), next());
        let count = next() % 40;
        let scenario = scenario(key, (loc, scale), count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
        values += usize::from(scenario.expected_error().is_none());
    }
    assert!(judged == 400 && values > 20, "{values}");
}

#[test]
fn uniform_typed_error_scenarios_agree_with_the_library_kinds() {
    let mut judged = 0;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits) {
        for count in [0u64, 1, 1000, u64::MAX] {
            for interval in [(bad, ONE), (0, bad)] {
                let scenario = scenario(KEY, interval, count);
                assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
                judged += 1;
            }
        }
    }
    for (key, interval, count, kind) in [
        (KEY, (MAX, MAX), 3, ErrorKind::Shape),
        (KEY, (0, (-1.0f32).to_bits()), 0, ErrorKind::Shape),
        (KEY, UNIT, 1 << 62, ErrorKind::Layout),
        (KEY, UNIT, u64::MAX, ErrorKind::Layout),
        ((1, u64::MAX), UNIT, 1, ErrorKind::Shape),
        ((1, u64::MAX - 999), UNIT, 1000, ErrorKind::Shape),
        ((1, u64::MAX - 5), UNIT, 1 << 40, ErrorKind::Shape),
    ] {
        let scenario = scenario(key, interval, count);
        assert_eq!(scenario.expected_error(), Some(kind));
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
    }
    assert_eq!(judged, 31);
}

#[test]
fn uniform_typed_oracle_agrees_with_the_library_on_the_zero_sign_repair_tie() {
    // `loc = -0.0` with a one-step subnormal width: a unit above one half rounds to the width
    // itself, which is repaired to `+0`, and `max(+0, -0)` must keep agreeing with the library
    // (the repaired lane keeps `loc`'s `-0`).
    let mut repaired = 0;
    for interval in [
        (NEGATIVE_ZERO, 1),
        (NEGATIVE_ZERO, 2),
        (0, 1),
        (NEGATIVE_ZERO | 1, 1),
    ] {
        for key in [KEY, (0, 0), (5, 1 << 33)] {
            let scenario = scenario(key, interval, 1000);
            assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
            repaired += lanes(&scenario)
                .iter()
                .filter(|lane| **lane == NEGATIVE_ZERO)
                .count();
        }
    }
    assert!(repaired > 100, "{repaired}");
}
