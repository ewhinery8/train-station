//! Tests of the C128 source class and its float and complex targets.

use super::{C128, C128Target, COMPLEX128_PART};
use crate::correctness::oracle::int_cast::{Class, Mode, NUMERICS, numeric, verdict};
use crate::correctness::oracle::int_cast_bf16::BF16;
use crate::correctness::oracle::int_cast_c64::{C64, COMPLEX64_PART};
use crate::correctness::oracle::int_cast_f16::{HALF, numeric_or_half};

fn element(real: f64, imaginary: f64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

fn convert(to: &str, mode: Mode, real: f64, imaginary: f64) -> Option<Vec<u8>> {
    verdict(&C128, numeric(to), mode, &element(real, imaginary)).ok()
}

#[test]
fn the_numeric_table_and_the_other_classes_are_unchanged_and_c128_is_outside_them() {
    assert_eq!(NUMERICS.len(), 13);
    assert!(NUMERICS.iter().all(|entry| entry.name != "c128"));
    assert_eq!(C128.width(), 16);
    assert_eq!(numeric_or_half("c128"), &C128);
    assert_eq!(numeric_or_half("c64"), &C64);
    assert_eq!(numeric_or_half("bf16"), &BF16);
    assert_eq!(numeric_or_half("f16"), &HALF);
    assert_eq!(numeric_or_half("i128"), numeric("i128"));
    assert!(matches!(C128.class, Class::Complex(part) if part == COMPLEX128_PART));
    assert!(matches!(C64.class, Class::Complex(part) if part == COMPLEX64_PART));
    assert!(matches!(
        numeric("f64").class,
        Class::Float(format) if format == COMPLEX128_PART
    ));
    assert_ne!(COMPLEX128_PART, COMPLEX64_PART);
    assert!(C128.int_spec().is_none());
    assert_ne!(C128, C64);
    assert_ne!(C128, HALF);
    assert_ne!(C128, BF16);
}

#[test]
fn an_integer_target_reads_the_real_part_only() {
    // The imaginary part is NaN, infinite, negative zero or beyond every integer range: the
    // result is the real part's, in every mode.
    for imaginary in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.5,
        f64::MAX,
        -f64::MAX,
        f64::from_bits(1),
        1e300,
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
    assert_eq!(convert("i32", Mode::Truncate, f64::NAN, 1.0), None);
    assert_eq!(
        convert("i32", Mode::Saturate, f64::NAN, 1.0),
        Some(vec![0; 4])
    );
    assert_eq!(convert("u8", Mode::Exact, 256.0, 0.0), None);
    assert_eq!(
        convert("u8", Mode::Saturate, 256.0, f64::NAN),
        Some(vec![255])
    );
}

#[test]
fn the_f64_real_part_decides_edges_an_f32_real_part_cannot_reach() {
    // 2^53 + 2 is an F64 whole number that no F32 holds and I64 takes exactly.
    let above_f32_grid = 9_007_199_254_740_994.0f64;
    assert_eq!(
        convert("i64", Mode::Exact, above_f32_grid, f64::NAN),
        Some(9_007_199_254_740_994i64.to_le_bytes().to_vec())
    );

    // 2^63 is one above I64's greatest value and within U64; 2^64 is above U64.
    assert_eq!(convert("i64", Mode::Exact, 2f64.powi(63), 0.0), None);
    assert_eq!(
        convert("u64", Mode::Exact, 2f64.powi(63), 0.0),
        Some((1u64 << 63).to_le_bytes().to_vec())
    );
    assert_eq!(convert("u64", Mode::Exact, 2f64.powi(64), 0.0), None);
    assert_eq!(
        convert("u64", Mode::Saturate, 2f64.powi(64), 0.0),
        Some(u64::MAX.to_le_bytes().to_vec())
    );

    // 2^127 is above I128 and within U128; 2^128 is above U128, as is 1e300.
    assert_eq!(convert("i128", Mode::Exact, 2f64.powi(127), 0.0), None);
    assert_eq!(
        convert("u128", Mode::Exact, 2f64.powi(127), -0.0),
        Some((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(convert("u128", Mode::Exact, 2f64.powi(128), 0.0), None);
    assert_eq!(convert("u128", Mode::Exact, 1e300, 0.0), None);
    assert_eq!(
        convert("u128", Mode::Saturate, 1e300, 0.0),
        Some(u128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("i128", Mode::Saturate, f64::MAX, 0.0),
        Some(i128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("i128", Mode::Exact, -(2f64.powi(127)), 0.0),
        Some(i128::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("u128", Mode::Exact, -1.0, 0.0), None);
    assert_eq!(
        convert("u128", Mode::Saturate, f64::NEG_INFINITY, 0.0),
        Some(vec![0; 16])
    );

    // The greatest F64 below 2^63 is 2^63 - 1024, an exact I64.
    assert_eq!(
        convert("i64", Mode::Exact, 9_223_372_036_854_774_784.0, 0.0),
        Some(9_223_372_036_854_774_784i64.to_le_bytes().to_vec())
    );

    // 2^52 - 0.5 is the greatest F64 fraction (above it every F64 is whole): Truncate cuts it,
    // Exact refuses it.
    let fraction = 4_503_599_627_370_495.5f64;
    assert_eq!(convert("i64", Mode::Exact, fraction, 0.0), None);
    assert_eq!(
        convert("i64", Mode::Truncate, fraction, 0.0),
        Some(4_503_599_627_370_495i64.to_le_bytes().to_vec())
    );
}

#[test]
fn bool_reads_both_components() {
    // True when either component is nonzero; NaN and infinity count as nonzero.
    for (real, imaginary, truth) in [
        (0.0f64, 0.0f64, false),
        (-0.0, -0.0, false),
        (0.0, f64::from_bits(1), true),
        (f64::from_bits(1), 0.0, true),
        (0.0, 0.5, true),
        (0.5, 0.0, true),
        (0.0, f64::NAN, true),
        (f64::NAN, 0.0, true),
        (f64::INFINITY, f64::NEG_INFINITY, true),
        (1e300, 0.0, true),
    ] {
        for mode in [Mode::Truncate, Mode::Saturate] {
            assert_eq!(
                convert("bool", mode, real, imaginary),
                Some(vec![u8::from(truth)]),
                "{real} {imaginary} {mode:?}"
            );
        }
    }

    // Exact: a real 0 or 1 beside a zero imaginary part of either sign, nothing else.
    for (real, imaginary) in [(0.0f64, 0.0f64), (1.0, 0.0), (1.0, -0.0), (-0.0, 0.0)] {
        assert!(convert("bool", Mode::Exact, real, imaginary).is_some());
    }

    for (real, imaginary) in [
        (0.0f64, 1.0f64),
        (0.0, f64::from_bits(1)),
        (0.5, 0.0),
        (-1.0, 0.0),
        (2.0, 0.0),
        (f64::NAN, 0.0),
        (0.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        assert_eq!(
            convert("bool", Mode::Exact, real, imaginary),
            None,
            "{real} {imaginary}"
        );
    }
}

fn target(target: C128Target, real: u64, imaginary: u64) -> Vec<u8> {
    target.convert(&[real.to_le_bytes(), imaginary.to_le_bytes()].concat())
}

#[test]
fn the_five_float_targets_have_their_widths() {
    let widths = C128Target::ALL.map(|entry| (entry.name(), entry.width()));
    assert_eq!(
        widths,
        [("f32", 4), ("f64", 8), ("f16", 2), ("bf16", 2), ("c64", 8)]
    );
    assert!(C128Target::C64.is_complex() && !C128Target::F64.is_complex());
    assert_eq!(C128Target::C64.component_width(), 4);
    assert_eq!(C128Target::F32.format(), COMPLEX64_PART);
    assert_eq!(C128Target::F64.format(), COMPLEX128_PART);
}

#[test]
fn a_real_target_takes_the_real_part_and_drops_the_imaginary_one() {
    let nan = 0x7FF8_0000_0000_0000;
    let one_and_half = 0x3FF8_0000_0000_0000;

    for imaginary in [
        0,
        0x8000_0000_0000_0000,
        nan,
        0x7FF0_0000_0000_0000,
        0x7FEF_FFFF_FFFF_FFFF,
        1,
    ] {
        assert_eq!(
            target(C128Target::F64, one_and_half, imaginary),
            one_and_half.to_le_bytes()
        );
        assert_eq!(
            target(C128Target::F32, one_and_half, imaginary),
            0x3FC0_0000u32.to_le_bytes()
        );
        assert_eq!(
            target(C128Target::Bf16, one_and_half, imaginary),
            0x3FC0u16.to_le_bytes()
        );
        assert_eq!(
            target(C128Target::F16, one_and_half, imaginary),
            0x3E00u16.to_le_bytes()
        );
    }

    // F64 keeps every real pattern, a subnormal and a signalling NaN payload included.
    for bits in [
        1u64,
        0x8000_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF0_0000_0000_0001,
    ] {
        assert_eq!(target(C128Target::F64, bits, 0), bits.to_le_bytes());
    }

    // 2^-149 is the smallest F32 subnormal and 2^-150 its tie to zero.
    assert_eq!(
        target(C128Target::F32, 0x36A0_0000_0000_0000, 0),
        1u32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, 0x3690_0000_0000_0000, 0),
        0u32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, 0x3690_0000_0000_0001, 0),
        1u32.to_le_bytes()
    );

    // 2^128 - 2^103 is the F32 overflow midpoint (ties to infinity); one F64 step below it
    // rounds to the greatest finite F32.
    assert_eq!(
        target(C128Target::F32, 0x47EF_FFFF_F000_0000, 0),
        0x7F80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, 0x47EF_FFFF_EFFF_FFFF, 0),
        0x7F7F_FFFFu32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, 0x7FEF_FFFF_FFFF_FFFF, 0),
        0x7F80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, 0xFFEF_FFFF_FFFF_FFFF, 0),
        0xFF80_0000u32.to_le_bytes()
    );
}

#[test]
fn one_rounding_from_f64_differs_from_rounding_through_f32() {
    // 1 + 2^-11 is the F16 tie (even 1.0); a value one F64 step above it rounds up, while
    // an F32 would already have dropped the excess and tied.
    let tie = 0x3FF0_0200_0000_0000u64;
    assert_eq!(target(C128Target::F16, tie, 0), 0x3C00u16.to_le_bytes());
    assert_eq!(target(C128Target::F16, tie + 1, 0), 0x3C01u16.to_le_bytes());
    assert_eq!(target(C128Target::F16, tie - 1, 0), 0x3C00u16.to_le_bytes());

    // 1 + 2^-8 is the BF16 tie, and 1 + 3 * 2^-8 ties up to the even 1 + 2^-6.
    let brain = 0x3FF0_1000_0000_0000u64;
    assert_eq!(target(C128Target::Bf16, brain, 0), 0x3F80u16.to_le_bytes());
    assert_eq!(
        target(C128Target::Bf16, brain + 1, 0),
        0x3F81u16.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::Bf16, brain + 0x2000_0000_0000, 0),
        0x3F82u16.to_le_bytes()
    );

    // 1 + 2^-24 is the F32 tie (even 1.0), one F64 step above rounds up.
    let single = 0x3FF0_0000_1000_0000u64;
    assert_eq!(
        target(C128Target::F32, single, 0),
        0x3F80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F32, single + 1, 0),
        0x3F80_0001u32.to_le_bytes()
    );

    // F16: 65520 ties to infinity and 65519.99999999999 stays at the greatest finite value.
    assert_eq!(
        target(C128Target::F16, 65520f64.to_bits(), 0),
        0x7C00u16.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F16, (65520f64.to_bits()) - 1, 0),
        0x7BFFu16.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F16, 1e300f64.to_bits(), 0),
        0x7C00u16.to_le_bytes()
    );

    // 2^-25 ties to zero and one F64 step above rounds to the smallest subnormal.
    assert_eq!(
        target(C128Target::F16, 2f64.powi(-25).to_bits(), 0),
        0u16.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::F16, 2f64.powi(-25).to_bits() + 1, 0),
        1u16.to_le_bytes()
    );

    // BF16 keeps F32's exponent range: 2^128 - 2^119 is its overflow midpoint.
    assert_eq!(
        target(C128Target::Bf16, 0x47EF_F000_0000_0000, 0),
        0x7F80u16.to_le_bytes()
    );
    assert_eq!(
        target(C128Target::Bf16, 0x47EF_EFFF_FFFF_FFFF, 0),
        0x7F7Fu16.to_le_bytes()
    );
}

#[test]
fn c64_narrows_each_component_on_its_own() {
    let wide = target(C128Target::C64, 1.5f64.to_bits(), (-2.0f64).to_bits());
    assert_eq!(wide[..4], 1.5f32.to_le_bytes());
    assert_eq!(wide[4..], (-2.0f32).to_le_bytes());

    // The real part overflows to infinity beside an ordinary imaginary part, and the reverse.
    let over = target(C128Target::C64, 1e300f64.to_bits(), 1.0f64.to_bits());
    assert_eq!(over[..4], f32::INFINITY.to_le_bytes());
    assert_eq!(over[4..], 1.0f32.to_le_bytes());
    let under = target(C128Target::C64, (-1.0f64).to_bits(), (-1e300f64).to_bits());
    assert_eq!(under[..4], (-1.0f32).to_le_bytes());
    assert_eq!(under[4..], f32::NEG_INFINITY.to_le_bytes());

    // A NaN real part never touches the imaginary one, and keeps its sign.
    let nan_real = target(C128Target::C64, 0xFFF8_0000_0000_0001, 1.0f64.to_bits());
    assert!(f32::from_le_bytes(nan_real[..4].try_into().unwrap()).is_nan());
    assert!(nan_real[3] & 0x80 != 0);
    assert_eq!(nan_real[4..], 1.0f32.to_le_bytes());
    let nan_imaginary = target(C128Target::C64, (-1.0f64).to_bits(), 0x7FF0_0000_0000_0001);
    assert_eq!(nan_imaginary[..4], (-1.0f32).to_le_bytes());
    assert!(f32::from_le_bytes(nan_imaginary[4..].try_into().unwrap()).is_nan());

    // Signed zeros and F32 subnormals survive per component.
    let zeros = target(C128Target::C64, 0x8000_0000_0000_0000, 0);
    assert_eq!(zeros[..4], (-0.0f32).to_le_bytes());
    assert_eq!(zeros[4..], 0.0f32.to_le_bytes());
    let tiny = target(
        C128Target::C64,
        0x36A0_0000_0000_0000,
        0xB6A0_0000_0000_0000,
    );
    assert_eq!(tiny[..4], 1u32.to_le_bytes());
    assert_eq!(tiny[4..], 0x8000_0001u32.to_le_bytes());
}

#[test]
fn every_nan_pattern_stays_a_nan_in_every_target() {
    for bits in (0x7FF0_0000_0000_0001u64..0x7FFF_FFFF_FFFF_FFFF)
        .step_by(0x0123_4567_89AB)
        .chain([
            0x7FFF_FFFF_FFFF_FFFF,
            0x7FF8_0000_0000_0000,
            0x7FF7_FFFF_FFFF_FFFF,
            0x7FF0_0000_0000_0001,
        ])
    {
        for negative in [0u64, 0x8000_0000_0000_0000] {
            for entry in C128Target::ALL {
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
                    "{bits:#018x}"
                );
                assert_ne!(word & ((1 << fraction_bits) - 1), 0, "{bits:#018x}");
                assert_eq!(
                    word >> (format.precision - 1 + format.exponent_bits),
                    negative >> 63
                );
            }
        }
    }
}
