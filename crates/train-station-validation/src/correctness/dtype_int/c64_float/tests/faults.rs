//! Planted faults against the C64-source float table of `cast_int`: each wrong
//! conversion rule must differ from the table on some row, the honest rule must not, and the
//! payload-sensitive comparison must not stand in for the component-wise one.

use super::super::super::{Expect, Scenario};
use super::super::{floats, scenarios};
use crate::correctness::oracle::int_cast_c64::C64Target;

type Fault = fn(C64Target, &[u8]) -> Vec<u8>;

fn real(element: &[u8]) -> f32 {
    f32::from_le_bytes(element[..4].try_into().unwrap())
}

fn real_bits(element: &[u8]) -> u32 {
    u32::from_le_bytes(element[..4].try_into().unwrap())
}

fn honest(target: C64Target, element: &[u8]) -> Vec<u8> {
    target.convert(element)
}

fn half(pattern: u16) -> Vec<u8> {
    pattern.to_le_bytes().to_vec()
}

/// A finite value past F16's greatest saturates to 65504 instead of overflowing to infinity.
fn overflow_saturates(target: C64Target, element: &[u8]) -> Vec<u8> {
    let out = target.convert(element);
    if target == C64Target::F16 && out[1] & 0x7F == 0x7C && real(element).is_finite() {
        return half(u16::from_le_bytes([out[0], out[1]]) & 0x8000 | 0x7BFF);
    }
    out
}

/// The overflow starts at the greatest F16 value itself: 65504 is already infinity.
fn overflow_one_step_early(target: C64Target, element: &[u8]) -> Vec<u8> {
    if target == C64Target::F16 && real(element).abs() == 65504.0 {
        return half(if real(element) < 0.0 { 0xFC00 } else { 0x7C00 });
    }
    target.convert(element)
}

/// A subnormal-grid tie rounds away from zero instead of to even.
fn subnormal_tie_away(target: C64Target, element: &[u8]) -> Vec<u8> {
    let (x, quantum) = (f64::from(real(element)).abs(), 2f64.powi(-24));
    if target == C64Target::F16 && x < 2f64.powi(-14) && (x / quantum).fract() == 0.5 {
        let sign = if real(element).is_sign_negative() {
            0x8000
        } else {
            0
        };
        return half(((x / quantum) + 0.5) as u16 | sign);
    }
    target.convert(element)
}

/// An F16 below its smallest normal flushes to a signed zero.
fn subnormal_flush(target: C64Target, element: &[u8]) -> Vec<u8> {
    let x = f64::from(real(element)).abs();
    if target == C64Target::F16 && x != 0.0 && x < 2f64.powi(-14) {
        return half(if real(element).is_sign_negative() {
            0x8000
        } else {
            0
        });
    }
    target.convert(element)
}

/// A BF16 that cuts the low sixteen bits instead of rounding.
fn bfloat16_truncation(target: C64Target, element: &[u8]) -> Vec<u8> {
    if target == C64Target::Bf16 && real(element).is_finite() {
        return half((real_bits(element) >> 16) as u16);
    }
    target.convert(element)
}

/// A BF16 tie rounds up in magnitude instead of to even.
fn bfloat16_tie_away(target: C64Target, element: &[u8]) -> Vec<u8> {
    let bits = real_bits(element);
    if target == C64Target::Bf16 && real(element).is_finite() && bits & 0xFFFF == 0x8000 {
        return half(((bits >> 16) + 1) as u16);
    }
    target.convert(element)
}

/// A real target that returns the imaginary part instead of the real one.
fn imaginary_for_real(target: C64Target, element: &[u8]) -> Vec<u8> {
    let swapped = [&element[4..], &element[..4]].concat();
    if target.is_complex() {
        return target.convert(element);
    }
    target.convert(&swapped)
}

/// A real target that adds the imaginary part to the real one.
fn imaginary_added(target: C64Target, element: &[u8]) -> Vec<u8> {
    let sum = real(element) + f32::from_le_bytes(element[4..].try_into().unwrap());
    if target.is_complex() {
        return target.convert(element);
    }
    target.convert(&[sum.to_le_bytes(), [0; 4]].concat())
}

/// A C128 whose imaginary part is dropped.
fn imaginary_dropped(target: C64Target, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        out[8..].fill(0);
    }
    out
}

/// A C128 with its two parts exchanged.
fn components_swapped(target: C64Target, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let (first, second) = out.split_at_mut(8);
        first.swap_with_slice(second);
    }
    out
}

/// A C128 that repeats the real part as the imaginary one.
fn imaginary_equals_real(target: C64Target, element: &[u8]) -> Vec<u8> {
    let mut out = target.convert(element);
    if target.is_complex() {
        let first = out[..8].to_vec();
        out[8..].copy_from_slice(&first);
    }
    out
}

/// A subnormal F32 that widens to F64 as a zero.
fn widening_flushes_subnormals(target: C64Target, element: &[u8]) -> Vec<u8> {
    let x = real(element);
    if matches!(target, C64Target::F64) && x != 0.0 && x.abs() < f32::MIN_POSITIVE {
        return (if x.is_sign_negative() { -0.0f64 } else { 0.0 })
            .to_le_bytes()
            .to_vec();
    }
    target.convert(element)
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
    C64Target::ALL.into_iter().any(|target| {
        rows.iter()
            .filter(|row| {
                row.name.starts_with(&format!("c64_{}_", target.name()))
                    && row.operands[0].view_shape().iter().product::<usize>() > 0
            })
            .any(|row| {
                let faulty: Vec<u8> = row.operands[0]
                    .logical()
                    .iter()
                    .flat_map(|element| fault(target, element))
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
        overflow_saturates,
        overflow_one_step_early,
        subnormal_tie_away,
        subnormal_flush,
        bfloat16_truncation,
        bfloat16_tie_away,
        imaginary_for_real,
        imaginary_added,
        imaginary_dropped,
        components_swapped,
        imaginary_equals_real,
        widening_flushes_subnormals,
    ] {
        assert!(table_rejects(fault));
    }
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
    let element =
        |real: u32, imaginary: u32| [real.to_le_bytes(), imaginary.to_le_bytes()].concat();

    for target in C64Target::ALL {
        let spec = floats(target);
        let quiet = target.convert(&element(0x7FC0_0000, 0));
        let loud = target.convert(&element(0xFF80_0001, 0));
        assert_ne!(quiet, loud);
        assert!(spec.element_agrees(&quiet, &loud), "{}", target.name());
        assert!(!bytewise(&quiet, &loud));

        let one = target.convert(&element(0x3F80_0000, 0));
        let two = target.convert(&element(0x4000_0000, 0));
        assert!(!spec.element_agrees(&one, &two));
        assert!(!spec.element_agrees(&quiet, &one));
        let (zero, negative) = (
            target.convert(&element(0, 0)),
            target.convert(&element(0x8000_0000, 0)),
        );
        assert!(
            !spec.element_agrees(&zero, &negative),
            "a signed zero is a different element"
        );
    }

    // A complex NaN real part never excuses a different imaginary part, and the reverse.
    let spec = floats(C64Target::C128);
    let one = C64Target::C128.convert(&element(0x7FC0_0000, 0x3F80_0000));
    let two = C64Target::C128.convert(&element(0xFFC0_0001, 0x4000_0000));
    assert!(!spec.element_agrees(&one, &two));

    let nan_imaginary = C64Target::C128.convert(&element(0x3F80_0000, 0x7FC0_0000));
    let other_nan = C64Target::C128.convert(&element(0x3F80_0000, 0xFF80_0001));
    assert!(spec.element_agrees(&nan_imaginary, &other_nan));

    assert!(!spec.element_agrees(
        &nan_imaginary,
        &C64Target::C128.convert(&element(0x4000_0000, 0x7FC0_0000))
    ));
}
