//! Planted faults against the C128-source float table of `cast_int`: each wrong
//! conversion rule must differ from the table on some row, the honest rule must not, and the
//! payload-sensitive comparison must not stand in for the component-wise one.

use super::super::super::super::{Expect, Scenario};
use super::super::{floats, scenarios};
use crate::correctness::oracle::int_cast_c128::C128Target;

type Fault = fn(C128Target, &[u8]) -> Vec<u8>;

fn real(element: &[u8]) -> f64 {
    f64::from_le_bytes(element[..8].try_into().unwrap())
}

fn imaginary(element: &[u8]) -> f64 {
    f64::from_le_bytes(element[8..].try_into().unwrap())
}

fn element(real: f64, imaginary: f64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

fn honest(target: C128Target, element: &[u8]) -> Vec<u8> {
    target.convert(element)
}

fn half(pattern: u16) -> Vec<u8> {
    pattern.to_le_bytes().to_vec()
}

fn sign_bit(value: f64) -> u16 {
    if value.is_sign_negative() { 0x8000 } else { 0 }
}

/// A half or bfloat16 result rounded twice: the F64 value is first rounded to an F32.
fn rounded_through_f32(target: C128Target, source: &[u8]) -> Vec<u8> {
    if matches!(target, C128Target::F16 | C128Target::Bf16) {
        return target.convert(&element(f64::from(real(source) as f32), 0.0));
    }
    target.convert(source)
}

/// An F64 result that went through F32 (the real part loses its low bits).
fn f64_through_f32(target: C128Target, source: &[u8]) -> Vec<u8> {
    if target == C128Target::F64 {
        return f64::from(real(source) as f32).to_le_bytes().to_vec();
    }
    target.convert(source)
}

/// A finite value past F16's greatest saturates to 65504 instead of overflowing to infinity.
fn overflow_saturates(target: C128Target, source: &[u8]) -> Vec<u8> {
    let out = target.convert(source);
    if target == C128Target::F16 && out[1] & 0x7F == 0x7C && real(source).is_finite() {
        return half(u16::from_le_bytes([out[0], out[1]]) & 0x8000 | 0x7BFF);
    }
    out
}

/// The overflow starts at the greatest F16 value itself: 65504 is already infinity.
fn overflow_one_step_early(target: C128Target, source: &[u8]) -> Vec<u8> {
    if target == C128Target::F16 && real(source).abs() == 65504.0 {
        return half(0x7C00 | sign_bit(real(source)));
    }
    target.convert(source)
}

/// An F32 overflow midpoint rounds down to the greatest finite value instead of to infinity.
fn f32_midpoint_down(target: C128Target, source: &[u8]) -> Vec<u8> {
    let midpoint = 2f64.powi(128) - 2f64.powi(103);
    if matches!(target, C128Target::F32 | C128Target::C64) && real(source).abs() == midpoint {
        let greatest = if real(source) < 0.0 {
            f32::MIN
        } else {
            f32::MAX
        };
        let mut out = target.convert(source);
        out[..4].copy_from_slice(&greatest.to_le_bytes());
        return out;
    }
    target.convert(source)
}

/// A subnormal-grid tie rounds away from zero instead of to even.
fn subnormal_tie_away(target: C128Target, source: &[u8]) -> Vec<u8> {
    let (x, quantum) = (real(source).abs(), 2f64.powi(-24));
    if target == C128Target::F16 && x < 2f64.powi(-14) && (x / quantum).fract() == 0.5 {
        return half(((x / quantum) + 0.5) as u16 | sign_bit(real(source)));
    }
    target.convert(source)
}

/// An F16 below its smallest normal flushes to a signed zero.
fn subnormal_flush(target: C128Target, source: &[u8]) -> Vec<u8> {
    let x = real(source).abs();
    if target == C128Target::F16 && x != 0.0 && x < 2f64.powi(-14) {
        return half(sign_bit(real(source)));
    }
    target.convert(source)
}

/// An F32 below its smallest normal flushes to a signed zero.
fn f32_subnormal_flush(target: C128Target, source: &[u8]) -> Vec<u8> {
    let x = real(source).abs();
    if target == C128Target::F32 && x != 0.0 && x < f64::from(f32::MIN_POSITIVE) {
        return if real(source).is_sign_negative() {
            (-0.0f32).to_le_bytes().to_vec()
        } else {
            0.0f32.to_le_bytes().to_vec()
        };
    }
    target.convert(source)
}

/// A BF16 that cuts the F32 value's low sixteen bits instead of rounding.
fn bfloat16_truncation(target: C128Target, source: &[u8]) -> Vec<u8> {
    if target == C128Target::Bf16 && real(source).is_finite() {
        return half(((real(source) as f32).to_bits() >> 16) as u16);
    }
    target.convert(source)
}

/// A C64 component that is cut (toward zero) instead of rounded to nearest.
fn c64_component_truncated(target: C128Target, source: &[u8]) -> Vec<u8> {
    let cut = |value: f64| -> f32 {
        let narrowed = value as f32;
        if narrowed.is_finite() && f64::from(narrowed).abs() > value.abs() {
            f32::from_bits(narrowed.to_bits() - 1)
        } else {
            narrowed
        }
    };

    if target == C128Target::C64 && real(source).is_finite() && imaginary(source).is_finite() {
        return [
            cut(real(source)).to_le_bytes(),
            cut(imaginary(source)).to_le_bytes(),
        ]
        .concat();
    }
    target.convert(source)
}

/// A real target that returns the imaginary part instead of the real one.
fn imaginary_for_real(target: C128Target, source: &[u8]) -> Vec<u8> {
    if target.is_complex() {
        return target.convert(source);
    }
    target.convert(&element(imaginary(source), 0.0))
}

/// A real target that adds the imaginary part to the real one.
fn imaginary_added(target: C128Target, source: &[u8]) -> Vec<u8> {
    if target.is_complex() {
        return target.convert(source);
    }
    target.convert(&element(real(source) + imaginary(source), 0.0))
}

/// A C64 whose imaginary part is dropped.
fn imaginary_dropped(target: C128Target, source: &[u8]) -> Vec<u8> {
    let mut out = target.convert(source);
    if target.is_complex() {
        out[4..].fill(0);
    }
    out
}

/// A C64 with its two parts exchanged.
fn components_swapped(target: C128Target, source: &[u8]) -> Vec<u8> {
    let mut out = target.convert(source);
    if target.is_complex() {
        let (first, second) = out.split_at_mut(4);
        first.swap_with_slice(second);
    }
    out
}

/// A C64 that repeats the real part as the imaginary one.
fn imaginary_equals_real(target: C128Target, source: &[u8]) -> Vec<u8> {
    let mut out = target.convert(source);
    if target.is_complex() {
        let first = out[..4].to_vec();
        out[4..].copy_from_slice(&first);
    }
    out
}

fn value_bytes(row: &Scenario) -> &[u8] {
    match &row.expect {
        Expect::Value { bytes, .. } => bytes,
        Expect::Error { .. } => panic!("{}: a float target never fails", row.name),
    }
}

/// Whether some row differs from what the faulty rule gives (under the component-wise NaN
/// comparison, so a rule that only moves a NaN payload is not what is being tested here).
fn table_rejects(fault: Fault) -> bool {
    let rows = scenarios();
    C128Target::ALL.into_iter().any(|target| {
        rows.iter()
            .filter(|row| {
                row.name.starts_with(&format!("c128_{}_", target.name()))
                    && row.operands[0].view_shape().iter().product::<usize>() > 0
            })
            .any(|row| {
                let faulty: Vec<u8> = row.operands[0]
                    .logical()
                    .iter()
                    .flat_map(|source| fault(target, source))
                    .collect();
                floats(target)
                    .first_disagreement(&faulty, value_bytes(row))
                    .is_some()
            })
    })
}

#[test]
fn planted_faults_are_rejected_and_the_control_is_not() {
    assert!(!table_rejects(honest));
    for fault in [
        rounded_through_f32,
        f64_through_f32,
        overflow_saturates,
        overflow_one_step_early,
        f32_midpoint_down,
        subnormal_tie_away,
        subnormal_flush,
        f32_subnormal_flush,
        bfloat16_truncation,
        c64_component_truncated,
        imaginary_for_real,
        imaginary_added,
        imaginary_dropped,
        components_swapped,
        imaginary_equals_real,
    ] {
        assert!(table_rejects(fault));
    }
}

/// The two double roundings are separately sensitive: the F16 and BF16 targets are each
/// rejected on their own rows, since the narrower formats' ties lie within one F32 step of a
/// value the F64 holds.
#[test]
fn rounding_through_f32_is_rejected_for_each_half_format() {
    let only = |wanted: C128Target| -> bool {
        let rows = scenarios();
        rows.iter()
            .filter(|row| row.name.starts_with(&format!("c128_{}_", wanted.name())))
            .any(|row| {
                let faulty: Vec<u8> = row.operands[0]
                    .logical()
                    .iter()
                    .flat_map(|source| rounded_through_f32(wanted, source))
                    .collect();
                floats(wanted)
                    .first_disagreement(&faulty, value_bytes(row))
                    .is_some()
            })
    };

    assert!(only(C128Target::F16));
    assert!(only(C128Target::Bf16));
}

/// The payload-sensitive fault: plain byte equality.
fn bytewise(ours: &[u8], theirs: &[u8]) -> bool {
    ours == theirs
}

/// The component-wise comparison accepts a NaN of another sign or payload and refuses a
/// different number on every target; plain byte equality would refuse the NaN pair, and the
/// planted bytewise rule is therefore the one that disagrees with the contract.
#[test]
fn the_nan_comparison_ignores_payloads_and_a_bytewise_rule_is_rejected() {
    let pattern =
        |real: u64, imaginary: u64| [real.to_le_bytes(), imaginary.to_le_bytes()].concat();

    for target in C128Target::ALL {
        let spec = floats(target);
        let quiet = target.convert(&pattern(0x7FF8_0000_0000_0000, 0));
        let loud = target.convert(&pattern(0xFFF0_0000_0000_0001, 0));
        assert_ne!(quiet, loud);
        assert!(spec.element_agrees(&quiet, &loud), "{}", target.name());
        assert!(!bytewise(&quiet, &loud));

        let one = target.convert(&element(1.0, 0.0));
        let two = target.convert(&element(2.0, 0.0));
        assert!(!spec.element_agrees(&one, &two));
        assert!(!spec.element_agrees(&quiet, &one));
        let (zero, negative) = (
            target.convert(&element(0.0, 0.0)),
            target.convert(&element(-0.0, 0.0)),
        );
        assert!(
            !spec.element_agrees(&zero, &negative),
            "a signed zero is a different element"
        );
    }

    // A complex NaN real part never excuses a different imaginary part, and the reverse.
    let spec = floats(C128Target::C64);
    let one = C128Target::C64.convert(&pattern(0x7FF8_0000_0000_0000, 1.0f64.to_bits()));
    let two = C128Target::C64.convert(&pattern(0xFFF8_0000_0000_0001, 2.0f64.to_bits()));
    assert!(!spec.element_agrees(&one, &two));

    let nan_imaginary = C128Target::C64.convert(&pattern(1.0f64.to_bits(), 0x7FF8_0000_0000_0000));
    let other_nan = C128Target::C64.convert(&pattern(1.0f64.to_bits(), 0xFFF0_0000_0000_0001));
    assert!(spec.element_agrees(&nan_imaginary, &other_nan));

    assert!(!spec.element_agrees(
        &nan_imaginary,
        &C128Target::C64.convert(&pattern(2.0f64.to_bits(), 0x7FF8_0000_0000_0000))
    ));
}
