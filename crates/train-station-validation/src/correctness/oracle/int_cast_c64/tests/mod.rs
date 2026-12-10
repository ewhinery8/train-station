use super::{C64, C64Target, COMPLEX64_PART};
use crate::correctness::oracle::int_cast::{Class, Mode, NUMERICS, numeric, verdict};
use crate::correctness::oracle::int_cast_bf16::BF16;
use crate::correctness::oracle::int_cast_f16::{HALF, numeric_or_half};

fn element(real: f32, imaginary: f32) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

fn convert(to: &str, mode: Mode, real: f32, imaginary: f32) -> Option<Vec<u8>> {
    verdict(&C64, numeric(to), mode, &element(real, imaginary)).ok()
}

#[test]
fn the_numeric_table_and_the_half_classes_are_unchanged_and_c64_is_outside_them() {
    assert_eq!(NUMERICS.len(), 13);
    assert!(NUMERICS.iter().all(|entry| entry.name != "c64"));
    assert_eq!(C64.width(), 8);
    assert_eq!(numeric_or_half("c64"), &C64);
    assert_eq!(numeric_or_half("bf16"), &BF16);
    assert_eq!(numeric_or_half("f16"), &HALF);
    assert_eq!(numeric_or_half("i128"), numeric("i128"));
    assert!(matches!(C64.class, Class::Complex(part) if part == COMPLEX64_PART));
    assert!(matches!(
        numeric("f32").class,
        Class::Float(format) if format == COMPLEX64_PART
    ));
    assert!(C64.int_spec().is_none());
    assert_ne!(C64, HALF);
    assert_ne!(C64, BF16);
}

#[test]
fn an_integer_target_reads_the_real_part_only() {
    // The imaginary part is NaN, infinite, negative zero or beyond every integer range: the
    // result is the real part's, in every mode.
    for imaginary in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.5,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1),
    ] {
        for mode in Mode::ALL {
            assert_eq!(
                convert("i32", mode, 7.0, imaginary),
                Some(7i32.to_le_bytes().to_vec()),
                "{imaginary} {mode:?}"
            );
            assert_eq!(
                convert("u8", mode, 255.0, imaginary),
                Some(vec![255]),
                "{imaginary} {mode:?}"
            );
        }
    }
    // A bad real part is the one that is refused, whatever the imaginary part.
    assert_eq!(convert("i32", Mode::Exact, 0.5, 0.0), None);
    assert_eq!(convert("i32", Mode::Truncate, f32::NAN, 1.0), None);
    assert_eq!(
        convert("i32", Mode::Saturate, f32::NAN, 1.0),
        Some(vec![0; 4])
    );
    assert_eq!(convert("u8", Mode::Exact, 256.0, 0.0), None);
    assert_eq!(
        convert("u8", Mode::Saturate, 256.0, f32::NAN),
        Some(vec![255])
    );
}

#[test]
fn the_real_part_decides_the_integer_range_edges_including_the_128_bit_ones() {
    // 2^127 is the first F32 above I128's greatest value and below U128's, 2^128 - 2^104 is
    // the greatest finite F32 and still below 2^128.
    let edge = 2f32.powi(127);
    assert_eq!(convert("i128", Mode::Exact, edge, 0.0), None);
    assert_eq!(
        convert("i128", Mode::Saturate, edge, 0.0),
        Some(i128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("u128", Mode::Exact, edge, f32::NAN),
        Some((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("u128", Mode::Exact, f32::MAX, 0.0),
        Some((u128::MAX - ((1u128 << 104) - 1)).to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("i128", Mode::Exact, -edge, 0.0),
        Some(i128::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("u128", Mode::Exact, -1.0, 0.0), None);
    assert_eq!(
        convert("u128", Mode::Truncate, -0.5, 0.0),
        Some(vec![0; 16])
    );
    assert_eq!(
        convert("u128", Mode::Saturate, f32::NEG_INFINITY, 0.0),
        Some(vec![0; 16])
    );

    // 2^31 is above I32 and 2^63 above I64.
    assert_eq!(convert("i32", Mode::Exact, 2f32.powi(31), 0.0), None);
    assert_eq!(
        convert("i32", Mode::Exact, -(2f32.powi(31)), 0.0),
        Some(i32::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("i64", Mode::Exact, 2f32.powi(63), 0.0), None);
}

#[test]
fn bool_reads_both_components() {
    // True when either component is nonzero; NaN and infinity count as nonzero.
    for (real, imaginary, truth) in [
        (0.0f32, 0.0f32, 0u8),
        (-0.0, 0.0, 0),
        (0.0, -0.0, 0),
        (-0.0, -0.0, 0),
        (1.0, 0.0, 1),
        (0.0, 1.0, 1),
        (0.0, f32::from_bits(1), 1),
        (f32::from_bits(1), 0.0, 1),
        (0.0, f32::NAN, 1),
        (f32::NAN, 0.0, 1),
        (0.0, f32::INFINITY, 1),
        (f32::NEG_INFINITY, 0.0, 1),
        (0.5, 0.5, 1),
    ] {
        for mode in [Mode::Truncate, Mode::Saturate] {
            assert_eq!(
                convert("bool", mode, real, imaginary),
                Some(vec![truth]),
                "{real} {imaginary} {mode:?}"
            );
        }
    }

    // Exact accepts a zero imaginary part (either sign) beside a real 0 or 1 only.
    for (real, imaginary, truth) in [
        (0.0f32, 0.0f32, 0u8),
        (-0.0, -0.0, 0),
        (0.0, -0.0, 0),
        (1.0, 0.0, 1),
        (1.0, -0.0, 1),
    ] {
        assert_eq!(
            convert("bool", Mode::Exact, real, imaginary),
            Some(vec![truth]),
            "{real} {imaginary}"
        );
    }

    for (real, imaginary) in [
        (0.0f32, 1.0f32),
        (1.0, 1.0),
        (0.0, f32::NAN),
        (1.0, f32::NAN),
        (1.0, f32::INFINITY),
        (0.0, f32::from_bits(1)),
        (0.5, 0.0),
        (2.0, 0.0),
        (-1.0, 0.0),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
        (f32::from_bits(1), 0.0),
    ] {
        assert_eq!(
            convert("bool", Mode::Exact, real, imaginary),
            None,
            "{real} {imaginary}"
        );
    }
}

fn target(target: C64Target, real: u32, imaginary: u32) -> Vec<u8> {
    target.convert(&[real.to_le_bytes(), imaginary.to_le_bytes()].concat())
}

#[test]
fn the_five_float_targets_have_their_widths() {
    let widths = C64Target::ALL.map(|entry| (entry.name(), entry.width()));
    assert_eq!(
        widths,
        [
            ("f32", 4),
            ("f64", 8),
            ("f16", 2),
            ("bf16", 2),
            ("c128", 16)
        ]
    );
    assert!(C64Target::C128.is_complex() && !C64Target::F64.is_complex());
    assert_eq!(C64Target::C128.component_width(), 8);
}

#[test]
fn a_real_target_widens_the_real_part_and_drops_the_imaginary_one() {
    let nan = 0x7FC0_0000;

    for imaginary in [0, 0x8000_0000, nan, 0x7F80_0000, 0x7F7F_FFFF, 1] {
        assert_eq!(
            target(C64Target::F32, 0x3FC0_0000, imaginary),
            0x3FC0_0000u32.to_le_bytes()
        );
        assert_eq!(
            target(C64Target::F64, 0x3FC0_0000, imaginary),
            0x3FF8_0000_0000_0000u64.to_le_bytes()
        );
        assert_eq!(
            target(C64Target::Bf16, 0x3FC0_0000, imaginary),
            0x3FC0u16.to_le_bytes()
        );
        assert_eq!(
            target(C64Target::F16, 0x3FC0_0000, imaginary),
            0x3E00u16.to_le_bytes()
        );
    }

    // The smallest F32 subnormal is 2^-149, a normal F64; -0 and infinity keep their form.
    assert_eq!(
        target(C64Target::F64, 1, 0),
        0x36A0_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(C64Target::F64, 0x8000_0000, 0),
        0x8000_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(C64Target::F64, 0xFF80_0000, 0),
        0xFFF0_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(C64Target::F64, 0x7F7F_FFFF, 0),
        0x47EF_FFFF_E000_0000u64.to_le_bytes()
    );
}

#[test]
fn f16_rounds_once_to_nearest_even_from_the_f32_value() {
    let half = |real: u32| target(C64Target::F16, real, 0);
    // 65504 is the greatest finite F16; 65520 is the halfway above it (odd neighbour, so the
    // tie goes to infinity) and 65519.996 is below it.
    assert_eq!(half(0x477F_E000), 0x7BFFu16.to_le_bytes());
    assert_eq!(half(0x477F_EFFF), 0x7BFFu16.to_le_bytes());
    assert_eq!(half(0x477F_F000), 0x7C00u16.to_le_bytes());
    assert_eq!(half(0xC77F_F000), 0xFC00u16.to_le_bytes());
    assert_eq!(half(0x4780_0000), 0x7C00u16.to_le_bytes());
    assert_eq!(half(0x7F7F_FFFF), 0x7C00u16.to_le_bytes());

    // 2^-25 is half the smallest subnormal (ties to even zero); 1.5 and 2.5 quanta tie to 2.
    assert_eq!(half(0x3300_0000), 0x0000u16.to_le_bytes());
    assert_eq!(half(0xB300_0000), 0x8000u16.to_le_bytes());
    assert_eq!(half(0x3300_0001), 0x0001u16.to_le_bytes());
    assert_eq!(half(0x33C0_0000), 0x0002u16.to_le_bytes());
    assert_eq!(half(0x3420_0000), 0x0002u16.to_le_bytes());

    // The halfway of the greatest subnormal and the smallest normal ties to the even normal.
    assert_eq!(half(0x387F_C000), 0x03FFu16.to_le_bytes());
    assert_eq!(half(0x387F_E000), 0x0400u16.to_le_bytes());
    assert_eq!(half(0x387F_DFFF), 0x03FFu16.to_le_bytes());
    assert_eq!(half(0x0000_0001), 0x0000u16.to_le_bytes());
}

#[test]
fn bfloat16_rounds_once_to_nearest_even_from_the_f32_value() {
    let brain = |real: u32| target(C64Target::Bf16, real, 0);
    assert_eq!(brain(0x3F80_8000), 0x3F80u16.to_le_bytes());
    assert_eq!(brain(0x3F80_8001), 0x3F81u16.to_le_bytes());
    assert_eq!(brain(0x3F81_8000), 0x3F82u16.to_le_bytes());
    assert_eq!(brain(0x3F7F_8000), 0x3F80u16.to_le_bytes());

    // The greatest bfloat16 is 0x7F7F; its upper halfway ties to infinity.
    assert_eq!(brain(0x7F7F_7FFF), 0x7F7Fu16.to_le_bytes());
    assert_eq!(brain(0x7F7F_8000), 0x7F80u16.to_le_bytes());
    assert_eq!(brain(0x7F7F_FFFF), 0x7F80u16.to_le_bytes());
    assert_eq!(brain(0xFF7F_FFFF), 0xFF80u16.to_le_bytes());

    // Subnormal ties: 0x8000 to zero, 0x18000 to 2, and the top subnormal rounds up to the
    // smallest normal.
    assert_eq!(brain(0x0000_8000), 0x0000u16.to_le_bytes());
    assert_eq!(brain(0x0001_8000), 0x0002u16.to_le_bytes());
    assert_eq!(brain(0x007F_8000), 0x0080u16.to_le_bytes());
    assert_eq!(brain(0x007F_FFFF), 0x0080u16.to_le_bytes());
}

#[test]
fn c128_widens_each_component_exactly() {
    let wide = target(C64Target::C128, 0x3FC0_0000, 0xC000_0000);
    assert_eq!(wide[..8], 1.5f64.to_le_bytes());
    assert_eq!(wide[8..], (-2.0f64).to_le_bytes());

    // A NaN real part never touches the imaginary part, and the reverse.
    let nan_real = target(C64Target::C128, 0xFFC0_0001, 0x3F80_0000);
    assert!(f64::from_le_bytes(nan_real[..8].try_into().unwrap()).is_nan());
    assert!(nan_real[7] & 0x80 != 0, "the NaN keeps its sign");
    assert_eq!(nan_real[8..], 1.0f64.to_le_bytes());
    let nan_imaginary = target(C64Target::C128, 0xBF80_0000, 0x7F80_0001);
    assert_eq!(nan_imaginary[..8], (-1.0f64).to_le_bytes());
    assert!(f64::from_le_bytes(nan_imaginary[8..].try_into().unwrap()).is_nan());
    let subnormal = target(C64Target::C128, 0x8000_0001, 1);
    assert_eq!(subnormal[..8], (-(2f64.powi(-149))).to_le_bytes());
    assert_eq!(subnormal[8..], 2f64.powi(-149).to_le_bytes());
}

#[test]
fn every_nan_pattern_stays_a_nan_in_every_target() {
    for bits in (0x7F80_0001u32..0x7FFF_FFFF).step_by(4099).chain([
        0x7FFF_FFFF,
        0x7FC0_0000,
        0x7FBF_FFFF,
        0x7F80_0001,
    ]) {
        for negative in [0u32, 0x8000_0000] {
            for entry in C64Target::ALL {
                let out = target(entry, bits | negative, 0);
                let format = entry.format();
                let word = u64::from_le_bytes(
                    [
                        &out[..entry.component_width()],
                        &[0; 8][..8 - entry.component_width()],
                    ]
                    .concat()
                    .try_into()
                    .unwrap(),
                );
                let fraction_bits = format.precision - 1;

                assert_eq!(
                    (word >> fraction_bits) & ((1 << format.exponent_bits) - 1),
                    (1 << format.exponent_bits) - 1,
                    "{bits:#010x}"
                );
                assert_ne!(word & ((1 << fraction_bits) - 1), 0, "{bits:#010x}");
                assert_eq!(
                    word >> (format.precision - 1 + format.exponent_bits),
                    u64::from(negative >> 31)
                );
            }
        }
    }
}
