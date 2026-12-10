//! Planted faults against the C128-source table of `cast_int`: each wrong
//! conversion rule must differ from the table on some row, and the honest rule must not.

use train_station::ErrorKind;

use super::super::super::Expect;
use super::super::super::cast::pair_scenarios;
use super::super::super::half_source::targets;
use super::super::scenarios;
use crate::correctness::dtype_int::tests::c64_source_tests::named;
use crate::correctness::oracle::int_cast::{Mode, Numeric, Rejection, convert_all, verdict};
use crate::correctness::oracle::int_cast_c128::C128;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

type Fault = fn(&Numeric, &Numeric, Mode, &[u8]) -> Result<Vec<u8>, Rejection>;

fn component(element: &[u8], part: usize) -> f64 {
    f64::from_le_bytes(element[part * 8..part * 8 + 8].try_into().unwrap())
}

#[allow(clippy::too_many_arguments)]
fn honest(from: &Numeric, to: &Numeric, mode: Mode, element: &[u8]) -> Result<Vec<u8>, Rejection> {
    verdict(from, to, mode, element)
}

/// An integer target that examines the imaginary part: a NaN or infinite one is refused.
#[allow(clippy::too_many_arguments)]
fn imaginary_part_examined(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    if to.name != "bool" && !component(element, 1).is_finite() {
        return Err(Rejection::NotANumber);
    }
    verdict(from, to, mode, element)
}

/// Bool that reads only the real part.
#[allow(clippy::too_many_arguments)]
fn bool_reading_only_the_real_part(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    if to.name != "bool" {
        return verdict(from, to, mode, element);
    }
    let mut real_only = element.to_vec();
    real_only[8..].fill(0);
    verdict(from, to, mode, &real_only)
}

/// An integer target that reads the real part through F32 (the C64 component format) instead
/// of as the F64 it is.
#[allow(clippy::too_many_arguments)]
fn real_part_read_through_f32(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    if to.name == "bool" {
        return verdict(from, to, mode, element);
    }
    let mut narrowed = element.to_vec();
    let real = f64::from(component(element, 0) as f32);
    narrowed[..8].copy_from_slice(&real.to_le_bytes());
    verdict(from, to, mode, &narrowed)
}

/// An I128 saturation that stops one short of the greatest value.
#[allow(clippy::too_many_arguments)]
fn wrong_128_bit_bound(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    match verdict(from, to, mode, element) {
        Ok(bytes)
            if mode == Mode::Saturate && to.name == "i128" && bytes == i128::MAX.to_le_bytes() =>
        {
            Ok((i128::MAX - 1).to_le_bytes().to_vec())
        }
        other => other,
    }
}

/// A U128 that accepts 2^128 as the greatest value instead of refusing it.
#[allow(clippy::too_many_arguments)]
fn u128_bound_one_power_high(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    let real = component(element, 0);
    if to.name == "u128" && mode == Mode::Exact && real == 2f64.powi(128) {
        return Ok(u128::MAX.to_le_bytes().to_vec());
    }
    verdict(from, to, mode, element)
}

/// An integer target that reads the imaginary part instead of the real one.
#[allow(clippy::too_many_arguments)]
fn swapped_components(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    let mut swapped = element[8..].to_vec();
    swapped.extend_from_slice(&element[..8]);
    verdict(from, to, mode, &swapped)
}

/// The NaN rules of Truncate and Saturate exchanged (a NaN real part).
#[allow(clippy::too_many_arguments)]
fn swapped_nan_rule(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    if to.name == "bool" || !component(element, 0).is_nan() {
        return verdict(from, to, mode, element);
    }
    match mode {
        Mode::Truncate => Ok(vec![0; to.width()]),
        Mode::Saturate => Err(Rejection::NotANumber),
        Mode::Exact => verdict(from, to, mode, element),
    }
}

/// Whether some row of the table differs from what the faulty rule would give.
fn table_rejects(fault: Fault) -> bool {
    targets().any(|to| {
        Mode::ALL.into_iter().any(|mode| {
            pair_scenarios(&C128, to, mode).iter().any(|row| {
                let mut faulty = Vec::new();
                let mut failure = None;
                for (index, element) in row.operands[0].logical().iter().enumerate() {
                    match fault(&C128, to, mode, element) {
                        Ok(bytes) => faulty.extend(bytes),
                        Err(_) => {
                            failure = Some(index);
                            break;
                        }
                    }
                }
                let faulty = match failure {
                    Some(index) => Expect::Error {
                        kind: ErrorKind::Execution,
                        index: Some(index),
                    },
                    None => Expect::Value {
                        shape: row.operands[0].view_shape(),
                        bytes: faulty,
                    },
                };
                faulty != row.expect
            })
        })
    })
}

#[test]
fn planted_faults_are_rejected_and_the_control_is_not() {
    assert!(!table_rejects(honest));
    assert!(table_rejects(imaginary_part_examined));
    assert!(table_rejects(bool_reading_only_the_real_part));
    assert!(table_rejects(real_part_read_through_f32));
    assert!(table_rejects(wrong_128_bit_bound));
    assert!(table_rejects(u128_bound_one_power_high));
    assert!(table_rejects(swapped_components));
    assert!(table_rejects(swapped_nan_rule));

    // The oracle is the table's judge: a row is exactly `convert_all` of its elements.
    let rows = scenarios();
    let row = named(&rows, "c128_i16_saturate");
    let elements = row.operands[0].logical().concat();
    let want = convert_all(&C128, numeric_or_half("i16"), Mode::Saturate, &elements);
    assert_eq!(
        Ok(match &row.expect {
            Expect::Value { bytes, .. } => bytes.clone(),
            Expect::Error { .. } => panic!("Saturate to I16 holds only clean lanes"),
        }),
        want.map_err(|_: usize| ())
    );
}
