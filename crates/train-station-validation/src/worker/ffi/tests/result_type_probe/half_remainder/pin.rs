//! The produced half `remainder` pins against native `at::remainder` (recipe 120): every row
//! gives the same bits natively and in the candidate at one and four workers, except the named
//! native-only exception, a NaN where the F32 quotient of a finite pair overflows (the
//! `Vectorized<float>::fmod` lane the candidate does not copy; it reaches F32 and BF16 results).
//! Every native difference must be that exception on a row pinned `QuotientOverflow`. A row with an
//! integer operand is also compared with the native conversion expectation of its scenario (the
//! integer widened through F32 before the half), which differs from the independent single
//! rounding only where that double rounding changes a value: the candidate equals the independent
//! expectation, native equals the conversion expectation, and the rows where they differ are
//! counted. Rows with an I128/U128 operand cannot be carried by the native ABI and are skipped.

use std::collections::HashMap;

use super::views::run_fixture;
use crate::correctness::half_floor_remainder::pin::{Native, Pin, pins};
use crate::correctness::half_floor_remainder::scenarios;
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};
use crate::worker::process::encode_tensor_bytes;

/// Bytes of one float element of `dtype`.
fn width(dtype: &str) -> usize {
    match dtype {
        "f16" | "bf16" => 2,
        "f32" => 4,
        _ => 8,
    }
}

fn is_nan(dtype: &str, element: &[u8]) -> bool {
    match dtype {
        "f16" => {
            let bits = u16::from_le_bytes(element.try_into().unwrap());
            bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0
        }
        "bf16" => {
            let bits = u16::from_le_bytes(element.try_into().unwrap());
            bits & 0x7f80 == 0x7f80 && bits & 0x007f != 0
        }
        "f32" => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
    }
}

/// Native elements that differ from `reference`, every one a NaN where the reference is not.
fn lane_differences(row: &Pin, reference: &[u8], native: &[u8]) -> usize {
    assert_eq!(reference.len(), native.len(), "{} length", row.name);

    let step = width(row.result);
    let mut differences = 0;
    for (index, (want, got)) in reference
        .chunks_exact(step)
        .zip(native.chunks_exact(step))
        .enumerate()
    {
        let same = want == got || (is_nan(row.result, want) && is_nan(row.result, got));

        if same {
            continue;
        }

        assert!(
            row.native == Native::QuotientOverflow
                && matches!(row.result, "f32" | "bf16")
                && is_nan(row.result, got)
                && !is_nan(row.result, want),
            "{}[{index}] differs outside the named lane exception",
            row.name
        );
        differences += 1;
    }

    differences
}

/// Elements of `got` that differ from `want` bit for bit, NaN against NaN excepted.
fn lane_differences_any(row: &Pin, want: &[u8], got: &[u8]) -> usize {
    assert_eq!(want.len(), got.len(), "{} length", row.name);

    let step = width(row.result);
    want.chunks_exact(step)
        .zip(got.chunks_exact(step))
        .filter(|(want, got)| want != got && !(is_nan(row.result, want) && is_nan(row.result, got)))
        .count()
}

fn candidate_bytes(row: &Pin) -> Vec<u8> {
    let inputs = row.fixture.import().unwrap();
    let output = inputs[0].remainder(&inputs[1]).unwrap();

    encode_tensor_bytes(&output).unwrap()
}

/// What native gives for each row: the scenario's integer-conversion expectation for a half-result
/// row, else the independent expectation.
fn references(rows: &[Pin]) -> Vec<(Vec<u8>, bool)> {
    let native: HashMap<_, _> = scenarios()
        .into_iter()
        .filter_map(|scenario| Some((scenario.name, scenario.native?)))
        .collect();

    rows.iter()
        .map(|row| match native.get(&row.name) {
            Some(conversion) => (
                conversion.bytes().to_vec(),
                conversion.bytes() != row.expected.bytes(),
            ),
            None => (row.expected.bytes().to_vec(), false),
        })
        .collect()
}

/// Per row: the lane-defect elements, and whether native differs from the independent expectation
/// by integer double rounding.
fn observe(workers: u32, rows: &[Pin]) -> Vec<(usize, bool)> {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();

    rows.iter()
        .zip(references(rows))
        .map(|(row, (reference, detour))| {
            let (dtype, native) = run_fixture(&context, &row.fixture);

            assert_eq!(dtype, row.result, "{} native result dtype", row.name);

            let lanes = lane_differences(row, &reference, &native);
            let candidate = candidate_bytes(row);
            assert_eq!(
                lane_differences_any(row, row.expected.bytes(), &candidate),
                0,
                "{} candidate equals the independent expectation",
                row.name
            );

            if !detour {
                let differences = lane_differences(row, &candidate, &native);
                assert_eq!(differences, lanes, "{} candidate equals native", row.name);
            }

            (lanes, detour)
        })
        .collect()
}

/// The candidate equals native bit for bit on every produced row at workers 1 and 4 except the
/// lane NaNs, which occur only on rows the pin names and are the same at both worker counts.
#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_candidate_equals_native_except_the_lane_defect() {
    let rows: Vec<Pin> = pins()
        .into_iter()
        .filter(|row| row.native != Native::WideInteger)
        .collect();
    let tables = [1, 4].map(|workers| observe(workers, &rows));

    assert_eq!(tables[0], tables[1]);
    for (row, &(count, _)) in rows.iter().zip(&tables[0]) {
        // A BF16 row can be pinned for a pair that native's scalar tail answers correctly.
        let named = row.native == Native::QuotientOverflow;
        assert!(
            if row.result == "bf16" {
                !(count > 0) || named
            } else {
                (count > 0) == named
            },
            "{} lane relation",
            row.name
        );
    }

    let defective = tables[0].iter().filter(|&&(count, _)| count > 0).count();
    let elements: usize = tables[0].iter().map(|&(count, _)| count).sum();
    let detours = tables[0].iter().filter(|&&(_, detour)| detour).count();

    println!(
        "half remainder rows={} lane-defect rows={defective} elements={elements} integer-detour rows={detours}",
        rows.len()
    );
    assert_eq!((rows.len(), defective, elements, detours), EXPECTED);
}

const EXPECTED: (usize, usize, usize, usize) = (412, 16, 299, 6);
