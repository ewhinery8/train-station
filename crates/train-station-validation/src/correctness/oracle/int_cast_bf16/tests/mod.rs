use super::{BF16, BFLOAT16, Bf16Target};
use crate::correctness::oracle::int_cast::Class;
use crate::correctness::oracle::int_cast::{Mode, NUMERICS, numeric, verdict};
use crate::correctness::oracle::int_cast_f16::{HALF, numeric_or_half};

fn convert(to: &str, mode: Mode, bits: u16) -> Option<Vec<u8>> {
    verdict(&BF16, numeric(to), mode, &bits.to_le_bytes()).ok()
}

#[test]
fn the_numeric_table_and_the_half_class_are_unchanged_and_bfloat16_is_outside_them() {
    assert_eq!(NUMERICS.len(), 13);
    assert!(NUMERICS.iter().all(|entry| entry.name != "bf16"));
    assert_eq!(BF16.width(), 2);
    assert_eq!(numeric_or_half("bf16"), &BF16);
    assert_eq!(numeric_or_half("f16"), &HALF);
    assert_eq!(numeric_or_half("u128"), numeric("u128"));
    assert!(matches!(
        HALF.class,
        Class::Float(format) if format.precision == 11 && format.exponent_bits == 5
    ));
    assert!(matches!(
        BF16.class,
        Class::Float(format) if format == BFLOAT16
    ));
    assert_ne!(BF16, HALF);
}

#[test]
fn bfloat16_fields_decide_the_small_integer_limits() {
    // 127.5 is 0x42FF (1.1111111 * 2^6) and 128.0 is 0x4300: the I8 limit lies between.
    assert_eq!(convert("i8", Mode::Exact, 0x42FF), None);
    assert_eq!(convert("i8", Mode::Truncate, 0x42FF), Some(vec![127]));
    assert_eq!(convert("i8", Mode::Exact, 0x4300), None);
    assert_eq!(convert("i8", Mode::Saturate, 0x4300), Some(vec![0x7F]));
    // -128.0 is 0xC300 and fits; -129 is 0xC301 and does not.
    assert_eq!(convert("i8", Mode::Exact, 0xC300), Some(vec![0x80]));
    assert_eq!(convert("i8", Mode::Exact, 0xC301), None);
    assert_eq!(convert("i8", Mode::Saturate, 0xC301), Some(vec![0x80]));
    // 255 is 0x437F (1.1111111 * 2^7) and 256 is 0x4380.
    assert_eq!(convert("u8", Mode::Exact, 0x437F), Some(vec![0xFF]));
    assert_eq!(convert("u8", Mode::Exact, 0x4380), None);
    assert_eq!(convert("u8", Mode::Saturate, 0x4380), Some(vec![0xFF]));
    // 32640 is 0x46FF, 32768 is 0x4700 and 65536 is 0x4780.
    assert_eq!(
        convert("i16", Mode::Exact, 0x46FF),
        Some(32640i16.to_le_bytes().to_vec())
    );
    assert_eq!(convert("i16", Mode::Exact, 0x4700), None);
    assert_eq!(
        convert("i16", Mode::Exact, 0xC700),
        Some(i16::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("u16", Mode::Exact, 0x4780), None);
    // 0x0001 is 2^-133: nonzero, fractional, and zero once truncated.
    assert_eq!(convert("bool", Mode::Exact, 0x0001), None);
    assert_eq!(convert("bool", Mode::Truncate, 0x0001), Some(vec![1]));
    assert_eq!(convert("i32", Mode::Truncate, 0x0001), Some(vec![0; 4]));
    assert_eq!(convert("bool", Mode::Exact, 0x8000), Some(vec![0]));
    assert_eq!(convert("bool", Mode::Exact, 0x3F80), Some(vec![1]));
    assert_eq!(convert("bool", Mode::Exact, 0x4000), None);
    assert_eq!(convert("u8", Mode::Truncate, 0xBF00), Some(vec![0]));
    assert_eq!(convert("u8", Mode::Truncate, 0xBF80), None);
}

#[test]
fn the_128_bit_edges_lie_inside_the_bfloat16_range() {
    // 2^127 is 0x7F00, one below it is 2^127 - 2^119 (0x7EFF), and the greatest finite value
    // 0x7F7F is 2^128 - 2^120: every positive finite value fits U128, only 0x7EFF and
    // below fit I128.
    assert_eq!(
        convert("i128", Mode::Exact, 0x7EFF),
        Some((i128::MAX - ((1i128 << 119) - 1)).to_le_bytes().to_vec())
    );
    assert_eq!(convert("i128", Mode::Exact, 0x7F00), None);
    assert_eq!(convert("i128", Mode::Truncate, 0x7F00), None);
    assert_eq!(
        convert("i128", Mode::Saturate, 0x7F00),
        Some(i128::MAX.to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("u128", Mode::Exact, 0x7F00),
        Some((1u128 << 127).to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("u128", Mode::Exact, 0x7F7F),
        Some((u128::MAX - ((1u128 << 120) - 1)).to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("i128", Mode::Saturate, 0x7F7F),
        Some(i128::MAX.to_le_bytes().to_vec())
    );
    // -2^127 is 0xFF00 and is I128's least value; one step below it does not fit.
    assert_eq!(
        convert("i128", Mode::Exact, 0xFF00),
        Some(i128::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("i128", Mode::Exact, 0xFF01), None);
    assert_eq!(
        convert("i128", Mode::Saturate, 0xFF7F),
        Some(i128::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(convert("u128", Mode::Exact, 0xBF80), None);
    assert_eq!(convert("u128", Mode::Saturate, 0xFF7F), Some(vec![0; 16]));
    // Two of the 64-bit edges: 2^63 is 0x5F00 and 2^64 is 0x5F80.
    assert_eq!(convert("i64", Mode::Exact, 0x5F00), None);
    assert_eq!(
        convert("u64", Mode::Exact, 0x5F00),
        Some((1u64 << 63).to_le_bytes().to_vec())
    );
    assert_eq!(convert("u64", Mode::Exact, 0x5F80), None);
}

#[test]
fn bfloat16_infinities_and_nans_follow_the_mode_rules() {
    for bits in [0x7F81u16, 0x7FC0, 0xFFC0, 0xFF81, 0x7FBF, 0xFFFF] {
        assert_eq!(convert("i32", Mode::Exact, bits), None);
        assert_eq!(convert("i32", Mode::Truncate, bits), None);
        assert_eq!(convert("i32", Mode::Saturate, bits), Some(vec![0; 4]));
        assert_eq!(convert("bool", Mode::Truncate, bits), Some(vec![1]));
    }
    assert_eq!(convert("i8", Mode::Saturate, 0x7F80), Some(vec![0x7F]));
    assert_eq!(convert("i8", Mode::Saturate, 0xFF80), Some(vec![0x80]));
    assert_eq!(convert("u8", Mode::Saturate, 0xFF80), Some(vec![0]));
    assert_eq!(convert("u8", Mode::Exact, 0x7F80), None);
    assert_eq!(
        convert("u128", Mode::Saturate, 0x7F80),
        Some(u128::MAX.to_le_bytes().to_vec())
    );
}

fn target(entry: Bf16Target, bits: u16) -> Vec<u8> {
    entry.convert(&bits.to_le_bytes())
}

#[test]
fn the_five_float_targets_have_their_widths() {
    let widths = Bf16Target::ALL.map(|entry| (entry.name(), entry.width()));
    assert_eq!(
        widths,
        [("f32", 4), ("f64", 8), ("f16", 2), ("c64", 8), ("c128", 16)]
    );
    assert_eq!(Bf16Target::C64.component_width(), 4);
    assert!(!Bf16Target::F16.is_complex());
}

#[test]
fn exact_widening_is_decided_by_the_fields() {
    // 1.0 is 0x3F80; 2^-133 is 0x0001, a subnormal in F32 (the top half of its layout) and
    // a normal in F64; -0 keeps its sign; 0x7F7F is 2^128 - 2^120.
    assert_eq!(
        target(Bf16Target::F32, 0x3F80),
        0x3F80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F64, 0x3F80),
        0x3FF0_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F32, 0x0001),
        0x0001_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F64, 0x0001),
        0x37A0_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F32, 0x007F),
        0x007F_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F32, 0x7F7F),
        0x7F7F_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F64, 0x7F7F),
        0x47EF_E000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F32, 0x8000),
        0x8000_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F32, 0xFF80),
        0xFF80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(Bf16Target::F64, 0x7F80),
        0x7FF0_0000_0000_0000u64.to_le_bytes()
    );
}

#[test]
fn binary16_takes_one_rounding_with_its_overflow_and_subnormal_edges() {
    // In range: 1.0 is 0x3C00; 65280 = 255 * 256 is 0x7BF8 (exact); 2^16 is past 65504 and
    // the halfway 65520, so infinity; the signs mirror.
    assert_eq!(target(Bf16Target::F16, 0x3F80), 0x3C00u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x477F), 0x7BF8u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0xC77F), 0xFBF8u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x4780), 0x7C00u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0xC780), 0xFC00u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x7F7F), 0x7C00u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x7F80), 0x7C00u16.to_le_bytes());
    // The smallest normal 2^-14 is 0x3880; one bfloat16 step below is 1020 * 2^-24.
    assert_eq!(target(Bf16Target::F16, 0x3880), 0x0400u16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x387F), 0x03FCu16.to_le_bytes());
    assert_eq!(target(Bf16Target::F16, 0x3881), 0x0408u16.to_le_bytes());
    // Quanta of 2^-24: 2^-25 is half a quantum (ties to the even zero), 1.5 * 2^-25 is
    // above it, 2^-24 is one quantum, 1.5 * 2^-24 ties 1 and 2 (even is 2), 2.5 * 2^-24
    // ties 2 and 3 (even is 2), 3.5 * 2^-24 ties 3 and 4 (even is 4).
    for (bits, want) in [
        (0x3300u16, 0x0000u16),
        (0x32FF, 0x0000),
        (0x3301, 0x0001),
        (0x3340, 0x0001),
        (0x3380, 0x0001),
        (0x33C0, 0x0002),
        (0x3400, 0x0002),
        (0x3420, 0x0002),
        (0x3440, 0x0003),
        (0x3460, 0x0004),
        (0xB300, 0x8000),
        (0xB3C0, 0x8002),
        (0x0001, 0x0000),
        (0x8001, 0x8000),
        (0x7F80, 0x7C00),
        (0xFF80, 0xFC00),
        (0x0000, 0x0000),
        (0x8000, 0x8000),
    ] {
        assert_eq!(
            target(Bf16Target::F16, bits),
            want.to_le_bytes(),
            "{bits:#06x}"
        );
    }
}

#[test]
fn a_complex_target_holds_the_real_value_and_a_positive_zero() {
    let real = target(Bf16Target::C64, 0xBF80);
    assert_eq!(real[..4], 0xBF80_0000u32.to_le_bytes());
    assert_eq!(real[4..], [0; 4]);
    let wide = target(Bf16Target::C128, 0x3F80);
    assert_eq!(wide[..8], 0x3FF0_0000_0000_0000u64.to_le_bytes());
    assert_eq!(wide[8..], [0; 8]);
    let nan = target(Bf16Target::C64, 0x7FC0);
    assert_eq!(nan[4..], [0; 4]);
    assert!(f32::from_le_bytes(nan[..4].try_into().unwrap()).is_nan());
}

#[test]
fn every_nan_pattern_stays_a_nan_and_every_other_pattern_stays_finite_or_infinite_by_value() {
    for bits in (0x7F81u16..=0x7FFF).chain(0xFF81..=0xFFFF) {
        for entry in Bf16Target::ALL {
            let out = target(entry, bits);
            let format = entry.format();
            let mut word = [0u8; 8];
            word[..entry.component_width()].copy_from_slice(&out[..entry.component_width()]);
            let real = u64::from_le_bytes(word);
            let fraction_bits = format.precision - 1;

            assert_eq!(
                (real >> fraction_bits) & ((1 << format.exponent_bits) - 1),
                (1 << format.exponent_bits) - 1,
                "{bits:#06x}"
            );
            assert_ne!(real & ((1 << fraction_bits) - 1), 0, "{bits:#06x}");
        }
    }

    // Finite BF16 values widen to finite F32 and F64 and to a finite or infinite F16.
    for bits in (0x0000u16..0x7F80).chain(0x8000..0xFF80) {
        for entry in [Bf16Target::F32, Bf16Target::F64] {
            let out = target(entry, bits);
            let finite = if entry == Bf16Target::F32 {
                f32::from_le_bytes(out[..].try_into().unwrap()).is_finite()
            } else {
                f64::from_le_bytes(out[..].try_into().unwrap()).is_finite()
            };
            assert!(finite, "{bits:#06x}");
        }
    }
}
