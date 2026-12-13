//! The oracle's own binary-format decode and rounding against the library's conversions.
use train_station::{Bf16, F16};

use super::super::format::Format;
use crate::contract::RangeKind;

/// Splitmix64: a deterministic stream for the rounding cross-checks.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn format(kind: RangeKind) -> Format {
    Format::of(kind).unwrap()
}

#[test]
fn construction_typed_oracle_decodes_every_half_pattern_like_the_library() {
    for kind in [RangeKind::F16, RangeKind::Bf16] {
        let half = format(kind);
        let wide = format(RangeKind::F64);
        for bits in 0..=u16::MAX {
            let library = match kind {
                RangeKind::F16 => f64::from(F16::from_bits(bits).to_f32()),
                _ => f64::from(Bf16::from_bits(bits).to_f32()),
            };
            let Some(exact) = half.decode(u64::from(bits)) else {
                assert!(!library.is_finite(), "{kind:?} {bits:#x}");
                continue;
            };

            assert_eq!(
                wide.round(exact),
                library.to_bits(),
                "{kind:?} {bits:#x} to f64"
            );
            assert_eq!(
                half.round(exact),
                u64::from(bits),
                "{kind:?} {bits:#x} round trip"
            );
        }
    }
}

#[test]
fn construction_typed_oracle_rounds_f64_values_once_like_the_library() {
    let mut state = 7;
    let wide = format(RangeKind::F64);
    let mut checked = 0;

    for _ in 0..60_000 {
        let bits = next(&mut state);
        let value = f64::from_bits(bits);
        // Near the half range and the F32 range, where subnormals, overflow and ties live.
        let scaled = match checked % 3 {
            0 => value,
            1 => f64::from_bits(bits & 0x800f_ffff_ffff_ffff | (1000 + bits % 48) << 52),
            _ => f64::from_bits(bits & 0x800f_ffff_ffff_ffff | (960 + bits % 120) << 52),
        };
        let Some(exact) = wide.decode(scaled.to_bits()) else {
            continue;
        };
        let round = |kind| format(kind).round(exact);

        assert_eq!(round(RangeKind::F16), u64::from(F16::from_f64(scaled).0));
        assert_eq!(round(RangeKind::Bf16), u64::from(Bf16::from_f64(scaled).0));
        assert_eq!(round(RangeKind::F32), u64::from((scaled as f32).to_bits()));
        assert_eq!(round(RangeKind::F64), scaled.to_bits());
        checked += 1;
    }
    assert!(checked > 50_000);
}

#[test]
fn construction_typed_oracle_rounds_integers_once_with_ties_to_even() {
    let mut state = 11;
    let mut checked = 0;

    for _ in 0..40_000 {
        let bits = next(&mut state);
        let width = 1 + bits % 127;
        let magnitude = u128::from(next(&mut state)) << 64 | u128::from(next(&mut state));
        let magnitude = magnitude >> (128 - width);
        // Exactly halfway between two neighbors of the target: the tie rule decides.
        let tie = ((magnitude | 1) << 3 | 4) << (bits % 64);
        for value in [magnitude, tie] {
            let f32_bits = format(RangeKind::F32).round((false, value, 0));
            let f64_bits = format(RangeKind::F64).round((false, value, 0));

            assert_eq!(f32_bits, u64::from((value as f32).to_bits()), "{value}");
            assert_eq!(f64_bits, (value as f64).to_bits(), "{value}");
            if value < 1 << 53 {
                let half = format(RangeKind::F16).round((true, value, 0));
                assert_eq!(half, u64::from(F16::from_f64(-(value as f64)).0), "{value}");
            }
            checked += 1;
        }
    }
    // The largest 128-bit integers overflow F16 and BF16 to infinity but not BF16's wide range.
    assert_eq!(format(RangeKind::F16).round((false, u128::MAX, 0)), 0x7c00);
    assert_eq!(format(RangeKind::Bf16).round((false, u128::MAX, 0)), 0x7f80);
    assert_eq!(
        format(RangeKind::F32).round((false, u128::MAX, 0)),
        0x7f80_0000
    );
    assert!(checked > 60_000);
}
