//! The C128-source table of `cast_int` into Bool and the ten integers.
//!
//! Built from the shipped table's constructors (`pair_scenarios`, `pair_layouts`) on the complex
//! oracle class with F64 components and shipped as `validate cast_int` rows under dtype `c128`.
//! An element is two F64 components, the real part first. Every integer target
//! reads the real part and never examines the imaginary one; Bool reads both. The float and
//! complex targets belong to the `float` table.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::cast::{pair_layouts, pair_scenarios, scenario};
use crate::correctness::dtype_int::half_source::targets;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c128::C128;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

pub(super) mod float;
#[cfg(test)]
mod tests;

/// The F64 pattern of a quiet NaN, the imaginary part of every ordinary element below: an
/// integer target must not look at it.
const QUIET_NAN: u64 = 0x7FF8_0000_0000_0000;

/// A C128 element from the bit patterns of its two components.
pub(super) fn c128_element(real: u64, imaginary: u64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// A whole number as the real part, beside a NaN imaginary part.
pub(super) fn c128_integer(value: u32) -> Vec<u8> {
    c128_element(f64::from(value).to_bits(), QUIET_NAN)
}

/// Layout pairs: an integer, a narrow unsigned, Bool, I64 (whose range an F64 whole number
/// reaches exactly), the two widest integers and a narrow signed.
pub(super) const LAYOUT_PAIRS: [(&str, &str); 7] = [
    ("c128", "i32"),
    ("c128", "u8"),
    ("c128", "bool"),
    ("c128", "i64"),
    ("c128", "i128"),
    ("c128", "u128"),
    ("c128", "i8"),
];

/// Exact failures at the first element, the last of a block tail and in a late partition,
/// beside the plain large-team row; every row to I32 except the range failures to I8, I64,
/// I128 and U128 and the Bool failure that only the imaginary part causes.
fn failure_scenarios() -> Vec<Scenario> {
    let (from, to) = (&C128, numeric_or_half("i32"));
    let ordinary = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| c128_integer((index % 100) as u32))
            .collect()
    };
    let with = |count: usize, bad: &[(usize, u64, u64)]| -> Vec<Vec<u8>> {
        let mut elements = ordinary(count);
        for (index, real, imaginary) in bad {
            elements[*index] = c128_element(*real, *imaginary);
        }
        elements
    };

    let (half, quarter, one_and_half) = (
        0x3FE0_0000_0000_0000u64,
        0x3FD0_0000_0000_0000u64,
        0x3FF8_0000_0000_0000u64,
    );
    let (nan, infinity, zero) = (QUIET_NAN, 0x7FF0_0000_0000_0000u64, 0u64);
    let mut out = Vec::new();

    for (name, count, bad) in [
        ("first", 8usize, vec![(0usize, half, zero)]),
        ("tail_1025", 1025, vec![(1024, half, nan)]),
        ("tail_2049", 2049, vec![(2048, nan, zero)]),
        (
            "block_edge",
            2048,
            vec![(1023, half, infinity), (1024, nan, nan)],
        ),
        (
            "lowest_of_three",
            3000,
            vec![
                (2999, quarter, zero),
                (1500, one_and_half, nan),
                (2048, infinity, zero),
            ],
        ),
    ] {
        out.push(scenario(
            format!("c128_fail_{name}"),
            Operand::new("input", "c128", &[count], &with(count, &bad)),
            (from, to, Mode::Exact),
        ));
    }

    // 128.0 is 0x4060000000000000, one above the I8 limit; 2^63 is 0x43E0000000000000, one
    // above the I64 limit; 2^127 is 0x47E0000000000000, one above the I128 limit; 2^128 is
    // 0x47F0000000000000, one above the U128 limit (an F64 reaches it, an F32 does not); -1.0
    // is 0xBFF0000000000000, below the U128 range.
    for (name, target, real) in [
        ("range_tail", "i8", 0x4060_0000_0000_0000u64),
        ("i64_tail", "i64", 0x43E0_0000_0000_0000),
        ("i128_tail", "i128", 0x47E0_0000_0000_0000),
        ("u128_tail", "u128", 0x47F0_0000_0000_0000),
        ("u128_negative_tail", "u128", 0xBFF0_0000_0000_0000),
    ] {
        out.push(scenario(
            format!("c128_fail_{name}"),
            Operand::new("input", "c128", &[1025], &with(1025, &[(1024, real, zero)])),
            (from, numeric_or_half(target), Mode::Exact),
        ));
    }

    // Bool in Exact: every lane is a clean 0 or 1 with a zero imaginary part but the tail,
    // where a real zero has an imaginary one (the real part alone is acceptable).
    let booleans: Vec<Vec<u8>> = (0..1025)
        .map(|index| c128_element(u64::from(index % 2 == 1) * 0x3FF0_0000_0000_0000, 0))
        .collect();
    let mut tail = booleans.clone();
    tail[1024] = c128_element(0, 0x3FF0_0000_0000_0000);

    out.push(scenario(
        "c128_fail_bool_imaginary_tail".to_string(),
        Operand::new("input", "c128", &[1025], &tail),
        (from, numeric_or_half("bool"), Mode::Exact),
    ));
    out.push(scenario(
        "c128_bool_exact_clean".to_string(),
        Operand::new("input", "c128", &[1025], &booleans),
        (from, numeric_or_half("bool"), Mode::Exact),
    ));

    let count = 200_000;
    let late = with(
        count,
        &[
            (171_000, nan, zero),
            (100_001, one_and_half, zero),
            (199_999, infinity, nan),
        ],
    );
    out.push(
        scenario(
            "c128_fail_late_partition".to_string(),
            Operand::new("input", "c128", &[count], &late),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );
    out.push(
        scenario(
            "c128_large_team".to_string(),
            Operand::new("input", "c128", &[count], &ordinary(count)),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );

    out
}

/// Every C128 to Bool and integer pair under every mode, then the layout, width and failure
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = targets()
        .flat_map(|to| {
            Mode::ALL
                .into_iter()
                .flat_map(move |mode| pair_scenarios(&C128, to, mode))
        })
        .collect();

    for (from, to) in LAYOUT_PAIRS {
        out.extend(pair_layouts(from, to));
    }
    out.extend(failure_scenarios());

    out
}
