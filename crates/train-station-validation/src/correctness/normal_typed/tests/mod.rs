//! The oracle against literals computed by an independent program, its own policy, and the
//! library run through the registry on the same requests (an independent cross-check: the
//! oracle never calls the core). Exact bytes are expected on this target/libm build only.
pub(super) mod faults;
pub(super) mod judge_tests;
pub(super) mod seeds_tests;

use train_station::ErrorKind;

use super::NormalScenario;
use super::oracle::{standard, stream_word};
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

pub(super) fn scenario(key: (u64, u64), parameters: (u32, u32), count: u64) -> NormalScenario {
    NormalScenario::new(key, parameters, count).unwrap()
}

/// What the library returns for the scenario's wire, run through the candidate registry.
pub(super) fn library(scenario: &NormalScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "normal",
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

pub(super) fn lanes(scenario: &NormalScenario) -> Vec<u32> {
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
fn normal_typed_oracle_matches_literal_stream_values_from_an_independent_program() {
    // Values computed once by a separate Python program from the documented stream (its own
    // finalizer, two substream words, `+ 1` in `first`, `>> 11` units, libm `log`/`cos`), one
    // F32 rounding. Seed 0 counter 0 is the zero word, so its first sample is the `first = 2^-53`
    // extreme, `sqrt(-2 ln 2^-53) cos(angle)`.
    type Row = ((u64, u64), (u32, u32), [u32; 4]);
    let rows: [Row; 4] = [
        (
            (0, 0),
            UNIT,
            [0xc072_b465, 0x3ef5_3d42, 0xbc2f_c8e1, 0x3fa3_b9c8],
        ),
        (
            KEY,
            UNIT,
            [0xc001_f26c, 0xc02b_1175, 0x3f5b_47a3, 0x3f07_f44f],
        ),
        (
            KEY,
            (0xc040_0000, TWO),
            [0xc0e1_f26c, 0xc105_88bb, 0xbfa4_b85d, 0xbff8_0bb1],
        ),
        (
            (0xdead_beef, 1 << 40),
            (0x4040_0000, 0x3f00_0000),
            [0x4062_ef01, 0x4047_3612, 0x4064_1778, 0x3fde_f74c],
        ),
    ];

    for (key, parameters, expected) in rows {
        let scenario = scenario(key, parameters, 4);
        assert_eq!(lanes(&scenario), expected, "{}", scenario.name());
    }
}

#[test]
fn normal_typed_oracle_publishes_the_exact_values_for_forced_first_words() {
    // `mix` is a bijection, so a key whose first word is all zero (`first = 2^-53`, the largest
    // magnitude) and one whose first word is all ones (`first = 1`, `standard = -0`) are solved
    // from the inverse finalizer by a separate program: seed 0 counters 0 and
    // 8,454,462,832,853,231,296.
    let (small_draw, one_draw) = (0u64, 8_454_462_832_853_231_296);
    assert_eq!(stream_word(0, small_draw, 0) >> 11, 0);
    assert_eq!(stream_word(0, one_draw, 0) >> 11, (1 << 53) - 1);

    // `first = 2^-53`: standard = 8.5714 * cos(angle), here -3.7923 (Python), so scale 2.66e38
    // (0x7f480000) overflows to `-Inf`.
    assert!((standard(0, small_draw) + 3.792_260_314_731_558).abs() < 1e-12);
    for (parameters, expected) in [
        (UNIT, 0xc072_b465),
        ((0x4120_0000, 0x4000_0000), 0x401a_9737),
        ((0, 0x7f48_0000), 0xff80_0000),
    ] {
        assert_eq!(
            lanes(&scenario((0, small_draw), parameters, 1)),
            [expected],
            "{parameters:?}"
        );
    }
    // `first = 1`: ln 1 = 0 and the sample is `loc` (the signed zero keeps the sign of `loc`).
    assert_eq!(standard(0, one_draw), -0.0);
    for (parameters, expected) in [
        (UNIT, 0),
        ((0x4120_0000, 0x4000_0000), 0x4120_0000),
        ((0, 0x7f48_0000), 0),
        ((NEGATIVE_ZERO, ONE), NEGATIVE_ZERO),
        ((MAX, MAX), MAX),
    ] {
        assert_eq!(
            lanes(&scenario((0, one_draw), parameters, 1)),
            [expected],
            "{parameters:?}"
        );
    }
}

#[test]
fn normal_typed_oracle_bounds_the_standard_value_over_a_large_stream() {
    let bound = (-2.0 * (-53.0 * std::f64::consts::LN_2)).sqrt();
    let mut largest = 0.0f64;
    for draw in 0..200_000u64 {
        let value = standard(23, draw);
        assert!(value.is_finite() && value.abs() <= bound + 1e-9, "{draw}");
        largest = largest.max(value.abs());
    }
    assert!(largest > 3.5, "{largest}");
}

#[test]
fn normal_typed_policy_orders_distribution_layout_and_counter_refusals() {
    let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits);
    let counts = [0u64, 1, 1000, 1 << 62, u64::MAX];
    for bad in nonfinite {
        for count in counts {
            for parameters in [(bad, ONE), (0, bad), (bad, bad)] {
                assert_eq!(
                    scenario((1, u64::MAX), parameters, count).expected,
                    Expected::Error(ErrorKind::Shape),
                    "{parameters:?} {count}"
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
fn normal_typed_refuses_counts_it_neither_materializes_nor_classes() {
    for count in [(1 << 20) + 1, 1 << 40, (1 << 62) - 1] {
        assert_eq!(
            NormalScenario::new(KEY, UNIT, count).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
    assert_eq!(scenario(KEY, UNIT, 1 << 20).expected_error(), None);
}

#[test]
fn normal_typed_has_no_endpoint_sum_guard_and_overflows_to_infinity() {
    // The uniform-only sum guard does not apply: every finite nonnegative pair is accepted.
    let half_max = 0x7eff_ffff;
    for (loc, scale) in [
        (MAX, MAX),
        (MAX, half_max),
        (half_max, MAX),
        (NEGATIVE_MAX, MAX),
        (MAX, ONE),
        (MAX, 0),
    ] {
        let scenario = scenario(KEY, (loc, scale), 64);
        assert_eq!(scenario.expected_error(), None, "{loc:08x} {scale:08x}");
        assert!(
            lanes(&scenario)
                .iter()
                .all(|lane| !f32::from_bits(*lane).is_nan())
        );
    }
    // `MAX + MAX * standard` leaves the F32 range on both sides, never NaN.
    let lanes = lanes(&scenario(KEY, (MAX, MAX), 64));
    let values: Vec<f32> = lanes.iter().map(|lane| f32::from_bits(*lane)).collect();
    assert!(values.iter().all(|value| !value.is_nan()));
    assert!(values.contains(&f32::INFINITY) && values.contains(&f32::NEG_INFINITY));
    assert!(values.iter().any(|value| value.is_finite()));
}

fn special_parameters() -> Vec<(u32, u32)> {
    let patterns = [
        0,
        NEGATIVE_ZERO,
        1,
        0x0080_0000,
        0x3f00_0000,
        ONE,
        TWO,
        0xbf80_0000,
        0x4b80_0000,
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
fn normal_typed_oracle_agrees_with_the_library_bit_for_bit() {
    let keys = [
        KEY,
        (0, 0),
        (u64::MAX, 0),
        (1, u64::MAX - 1_000),
        (23, 4_925_890),
    ];
    let mut judged = 0;
    for parameters in special_parameters() {
        for key in keys {
            for count in [0u64, 1, 2, 7, 100] {
                let scenario = scenario(key, parameters, count);
                assert!(
                    scenario.judge(&library(&scenario)),
                    "{} disagrees with the library",
                    scenario.name()
                );
                judged += 1;
            }
        }
    }
    assert!(judged > 3500, "{judged}");

    // Counts past the parallel threshold and at the oracle's bound.
    for (key, parameters, count) in [
        (KEY, UNIT, 65_537u64),
        ((9, 1 << 40), (0xc020_0000, 0x40a0_0000), 100_003),
        (KEY, (NEGATIVE_MAX, MAX), 70_001),
        ((3, 11), (0x0000_0001, 0x0000_0002), 1 << 20),
    ] {
        let scenario = scenario(key, parameters, count);
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
    }
}

#[test]
fn normal_typed_oracle_agrees_with_the_library_on_random_requests() {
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
fn normal_typed_error_scenarios_agree_with_the_library_kinds() {
    let mut judged = 0;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits) {
        for count in [0u64, 1, 1000, u64::MAX] {
            for parameters in [(bad, ONE), (0, bad)] {
                let scenario = scenario(KEY, parameters, count);
                assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
                judged += 1;
            }
        }
    }
    for (key, parameters, count, kind) in [
        (KEY, (0, (-1.0f32).to_bits()), 0, ErrorKind::Shape),
        (KEY, UNIT, 1 << 62, ErrorKind::Layout),
        (KEY, UNIT, u64::MAX, ErrorKind::Layout),
        ((1, u64::MAX), UNIT, 1, ErrorKind::Shape),
        ((1, u64::MAX - 999), UNIT, 1000, ErrorKind::Shape),
        ((1, u64::MAX - 5), UNIT, 1 << 40, ErrorKind::Shape),
    ] {
        let scenario = scenario(key, parameters, count);
        assert_eq!(scenario.expected_error(), Some(kind));
        assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
        judged += 1;
    }
    assert_eq!(judged, 30);
}

#[test]
fn normal_typed_oracle_agrees_with_the_library_on_overflow_and_signed_zero_rows() {
    // Overflow to both infinities, a lost-in-rounding scale, subnormal scales and signed zeros.
    let mut infinite = 0;
    for parameters in [
        (MAX, MAX),
        (NEGATIVE_MAX, MAX),
        (0, MAX),
        (0, 0x7f48_0000),
        (NEGATIVE_ZERO, ONE),
        (NEGATIVE_ZERO, 1),
        (0, 1),
        (MAX, 1),
        (ONE, 0x0000_0001),
    ] {
        for key in [KEY, (0, 0), (5, 1 << 33)] {
            let scenario = scenario(key, parameters, 1000);
            assert!(scenario.judge(&library(&scenario)), "{}", scenario.name());
            infinite += lanes(&scenario)
                .iter()
                .filter(|lane| f32::from_bits(**lane).is_infinite())
                .count();
        }
    }
    assert!(infinite > 1000, "{infinite}");
}
