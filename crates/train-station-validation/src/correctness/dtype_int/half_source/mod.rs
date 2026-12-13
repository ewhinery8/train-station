//! The F16-source table of `cast_int` into Bool and the ten integers.
//!
//! Shipped as `validate cast_int` rows under dtype `f16`, built from the shipped
//! table's constructors (`pair_scenarios`, `pair_layouts`) on the half oracle class; the float
//! and complex targets are `half_float`.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::cast::{pair_layouts, pair_scenarios, scenario};
use crate::correctness::oracle::int_cast::{Class, Mode, NUMERICS, Numeric};
use crate::correctness::oracle::int_cast_f16::{HALF, numeric_or_half};

/// Bool and the ten integers, in manifest order.
pub(super) fn targets() -> impl Iterator<Item = &'static Numeric> {
    NUMERICS
        .iter()
        .filter(|target| !matches!(target.class, Class::Float(_)))
}

/// A whole number below 2048, which a half holds exactly, as its little-endian bytes.
fn half_integer(value: u16) -> Vec<u8> {
    if value == 0 {
        return vec![0, 0];
    }
    let exponent = 15 - value.leading_zeros() as u16;
    let fraction = (value << (10 - exponent)) & 0x03FF;
    let bits = ((exponent + 15) << 10) | fraction;

    bits.to_le_bytes().to_vec()
}

/// Layout pairs: an integer, a narrow unsigned, Bool, the widest integer and a narrow signed.
const LAYOUT_PAIRS: [(&str, &str); 5] = [
    ("f16", "i32"),
    ("f16", "u8"),
    ("f16", "bool"),
    ("f16", "i128"),
    ("f16", "i8"),
];

/// Exact failures at the first element, the last of a block tail and in a late partition,
/// beside the plain large-team row; every row to I32 except the range failure to I8.
fn failure_scenarios() -> Vec<Scenario> {
    let (from, to) = (&HALF, numeric_or_half("i32"));
    let ordinary = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| half_integer((index % 100) as u16))
            .collect()
    };
    let with = |count: usize, bad: &[(usize, u16)]| -> Vec<Vec<u8>> {
        let mut elements = ordinary(count);
        for (index, bits) in bad {
            elements[*index] = bits.to_le_bytes().to_vec();
        }
        elements
    };

    let (half, quarter, nan, infinity) = (0x3800u16, 0x3400u16, 0x7E00u16, 0x7C00u16);
    let mut out = Vec::new();
    for (name, count, bad) in [
        ("first", 8usize, vec![(0usize, half)]),
        ("tail_1025", 1025, vec![(1024, half)]),
        ("tail_2049", 2049, vec![(2048, nan)]),
        ("block_edge", 2048, vec![(1023, half), (1024, nan)]),
        (
            "lowest_of_three",
            3000,
            vec![(2999, quarter), (1500, 0x3E00), (2048, infinity)],
        ),
    ] {
        out.push(scenario(
            format!("f16_fail_{name}"),
            Operand::new("input", "f16", &[count], &with(count, &bad)),
            (from, to, Mode::Exact),
        ));
    }

    // 128.0 is 0x5800, one above the I8 limit.
    out.push(scenario(
        "f16_fail_range_tail".to_string(),
        Operand::new("input", "f16", &[1025], &with(1025, &[(1024, 0x5800)])),
        (from, numeric_or_half("i8"), Mode::Exact),
    ));

    let count = 200_000;
    let late = with(
        count,
        &[(171_000, nan), (100_001, 0x3E00), (199_999, infinity)],
    );
    out.push(
        scenario(
            "f16_fail_late_partition".to_string(),
            Operand::new("input", "f16", &[count], &late),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );
    out.push(
        scenario(
            "f16_large_team".to_string(),
            Operand::new("input", "f16", &[count], &ordinary(count)),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );

    out
}

/// Every F16 to Bool and integer pair under every mode, then the layout, width and failure
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = targets()
        .flat_map(|to| {
            Mode::ALL
                .into_iter()
                .flat_map(move |mode| pair_scenarios(&HALF, to, mode))
        })
        .collect();
    for (from, to) in LAYOUT_PAIRS {
        out.extend(pair_layouts(from, to));
    }
    out.extend(failure_scenarios());

    out
}

#[cfg(test)]
mod tests;
