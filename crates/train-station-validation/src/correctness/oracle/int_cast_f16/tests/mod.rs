use super::{HALF, HalfTarget, numeric_or_half};
use crate::correctness::oracle::int_cast::{Mode, verdict};
use crate::correctness::oracle::int_cast::{NUMERICS, numeric};

fn convert(to: &str, mode: Mode, bits: u16) -> Option<Vec<u8>> {
    verdict(&HALF, numeric(to), mode, &bits.to_le_bytes()).ok()
}

#[test]
fn the_numeric_table_is_unchanged_and_the_half_class_is_outside_it() {
    assert_eq!(NUMERICS.len(), 13);
    assert!(NUMERICS.iter().all(|entry| entry.name != "f16"));
    assert_eq!(HALF.width(), 2);
    assert_eq!(numeric_or_half("f16"), &HALF);
    assert_eq!(numeric_or_half("i8"), numeric("i8"));
}

#[test]
fn half_fields_decide_the_integer_limits() {
    // 65504 is 0x7BFF: the greatest finite half, 31 * 2^11.
    assert_eq!(
        convert("i32", Mode::Exact, 0x7BFF),
        Some(65504i32.to_le_bytes().to_vec())
    );
    assert_eq!(
        convert("u16", Mode::Exact, 0x7BFF),
        Some(65504u16.to_le_bytes().to_vec())
    );
    assert_eq!(convert("i16", Mode::Exact, 0x7BFF), None);
    assert_eq!(
        convert("i16", Mode::Saturate, 0x7BFF),
        Some(i16::MAX.to_le_bytes().to_vec())
    );

    // 128.0 is 0x5800 and 127.9375 is 0x57FF: the i8 limit sits between them.
    assert_eq!(convert("i8", Mode::Exact, 0x5800), None);
    assert_eq!(convert("i8", Mode::Exact, 0x57FF), None);
    assert_eq!(convert("i8", Mode::Truncate, 0x57FF), Some(vec![127]));
    assert_eq!(convert("i8", Mode::Exact, 0xD800), Some(vec![0x80]));

    // 0x0001 is 2^-24: nonzero, fractional, and zero once truncated.
    assert_eq!(convert("bool", Mode::Exact, 0x0001), None);
    assert_eq!(convert("bool", Mode::Truncate, 0x0001), Some(vec![1]));
    assert_eq!(convert("i32", Mode::Truncate, 0x0001), Some(vec![0; 4]));
    assert_eq!(convert("bool", Mode::Exact, 0x8000), Some(vec![0]));
    assert_eq!(convert("u8", Mode::Truncate, 0xB800), Some(vec![0]));
    assert_eq!(convert("u8", Mode::Truncate, 0xBC00), None);
}

#[test]
fn half_infinities_and_nans_follow_the_mode_rules() {
    for bits in [0x7C01u16, 0x7E00, 0xFE00, 0xFC01] {
        assert_eq!(convert("i32", Mode::Exact, bits), None);
        assert_eq!(convert("i32", Mode::Truncate, bits), None);
        assert_eq!(convert("i32", Mode::Saturate, bits), Some(vec![0; 4]));
        assert_eq!(convert("bool", Mode::Truncate, bits), Some(vec![1]));
    }
    assert_eq!(convert("i8", Mode::Saturate, 0x7C00), Some(vec![0x7F]));
    assert_eq!(convert("i8", Mode::Saturate, 0xFC00), Some(vec![0x80]));
    assert_eq!(convert("u8", Mode::Saturate, 0xFC00), Some(vec![0]));
    assert_eq!(convert("u8", Mode::Exact, 0x7C00), None);
}

fn target(target: HalfTarget, bits: u16) -> Vec<u8> {
    target.convert(&bits.to_le_bytes())
}

#[test]
fn the_five_float_targets_have_their_widths() {
    let widths = HalfTarget::ALL.map(|entry| (entry.name(), entry.width()));
    assert_eq!(
        widths,
        [
            ("f32", 4),
            ("f64", 8),
            ("bf16", 2),
            ("c64", 8),
            ("c128", 16)
        ]
    );
    assert_eq!(HalfTarget::C64.component_width(), 4);
    assert!(!HalfTarget::Bf16.is_complex());
}

#[test]
fn exact_widening_is_decided_by_the_fields() {
    // 1.0 is 0x3C00; 65504 is 0x7BFF; 2^-24 is 0x0001, a subnormal; -0 keeps its sign.
    assert_eq!(
        target(HalfTarget::F32, 0x3C00),
        0x3F80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F64, 0x3C00),
        0x3FF0_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F32, 0x7BFF),
        0x477F_E000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F32, 0x0001),
        0x3380_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F64, 0x0001),
        0x3E70_0000_0000_0000u64.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F32, 0x03FF),
        0x387F_C000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F32, 0x8000),
        0x8000_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F32, 0xFC00),
        0xFF80_0000u32.to_le_bytes()
    );
    assert_eq!(
        target(HalfTarget::F64, 0x7C00),
        0x7FF0_0000_0000_0000u64.to_le_bytes()
    );
}

#[test]
fn bfloat16_rounds_once_to_nearest_even() {
    assert_eq!(target(HalfTarget::Bf16, 0x3C00), 0x3F80u16.to_le_bytes());

    // 1 + 4/1024 is the halfway of 1.0 and 1 + 2^-7: the even neighbour is 1.0.
    assert_eq!(target(HalfTarget::Bf16, 0x3C04), 0x3F80u16.to_le_bytes());

    // 1 + 12/1024 is the halfway of 1 + 2^-7 and 1 + 2^-6: the even neighbour is the upper.
    assert_eq!(target(HalfTarget::Bf16, 0x3C0C), 0x3F82u16.to_le_bytes());

    // Above and below the halfway.
    assert_eq!(target(HalfTarget::Bf16, 0x3C05), 0x3F81u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0x3C03), 0x3F80u16.to_le_bytes());

    // 65504 rounds up to 2^16, which bfloat16 holds; a negative value mirrors it.
    assert_eq!(target(HalfTarget::Bf16, 0x7BFF), 0x4780u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0xFBFF), 0xC780u16.to_le_bytes());

    // A half subnormal is a normal bfloat16.
    assert_eq!(target(HalfTarget::Bf16, 0x0001), 0x3380u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0x03FF), 0x3880u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0x8000), 0x8000u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0x7C00), 0x7F80u16.to_le_bytes());
    assert_eq!(target(HalfTarget::Bf16, 0xFC00), 0xFF80u16.to_le_bytes());
}

#[test]
fn a_complex_target_holds_the_real_value_and_a_positive_zero() {
    let real = target(HalfTarget::C64, 0xBC00);
    assert_eq!(real[..4], 0xBF80_0000u32.to_le_bytes());
    assert_eq!(real[4..], [0; 4]);
    let wide = target(HalfTarget::C128, 0x3C00);
    assert_eq!(wide[..8], 0x3FF0_0000_0000_0000u64.to_le_bytes());
    assert_eq!(wide[8..], [0; 8]);

    // A NaN keeps the zero imaginary part.
    let nan = target(HalfTarget::C64, 0x7E00);
    assert_eq!(nan[4..], [0; 4]);
    assert!(f32::from_le_bytes(nan[..4].try_into().unwrap()).is_nan());
}

#[test]
fn every_nan_pattern_stays_a_nan_in_every_target() {
    for bits in (0x7C01u16..=0x7FFF).chain(0xFC01..=0xFFFF) {
        for entry in HalfTarget::ALL {
            let out = target(entry, bits);
            let format = entry.format();
            let real = u64::from_le_bytes(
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
                (real >> fraction_bits) & ((1 << format.exponent_bits) - 1),
                (1 << format.exponent_bits) - 1,
                "{bits:#06x}"
            );
            assert_ne!(real & ((1 << fraction_bits) - 1), 0, "{bits:#06x}");
        }
    }
}
