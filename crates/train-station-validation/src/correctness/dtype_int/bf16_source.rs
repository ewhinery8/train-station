//! The BF16-source table of `cast_int` into Bool and the ten integers.
//!
//! Shipped as `validate cast_int` rows under dtype `bf16`, built from the
//! shipped table's constructors (`pair_scenarios`, `pair_layouts`) on the bfloat16 oracle class.
//! Beside the F16 table, a BF16 reaches 2^127 and 2^128 - 2^120, so the I128 and U128 targets
//! have real range edges here; the float and complex targets belong to the `bf16_float` table.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::cast::{pair_layouts, pair_scenarios, scenario};
use crate::correctness::dtype_int::half_source::targets;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_bf16::BF16;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

/// A whole number below 256, which a bfloat16 holds exactly, as its little-endian bytes.
pub(super) fn bf16_integer(value: u16) -> Vec<u8> {
    if value == 0 {
        return vec![0, 0];
    }
    let exponent = 15 - value.leading_zeros() as u16;
    let fraction = (value << (7 - exponent)) & 0x007F;
    let bits = ((exponent + 127) << 7) | fraction;

    bits.to_le_bytes().to_vec()
}

/// Layout pairs: an integer, a narrow unsigned, Bool, the two widest integers and a narrow
/// signed.
pub(super) const LAYOUT_PAIRS: [(&str, &str); 6] = [
    ("bf16", "i32"),
    ("bf16", "u8"),
    ("bf16", "bool"),
    ("bf16", "i128"),
    ("bf16", "u128"),
    ("bf16", "i8"),
];

/// Exact failures at the first element, the last of a block tail and in a late partition,
/// beside the plain large-team row; every row to I32 except the range failures to I8, I128 and
/// U128.
fn failure_scenarios() -> Vec<Scenario> {
    let (from, to) = (&BF16, numeric_or_half("i32"));
    let ordinary = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| bf16_integer((index % 100) as u16))
            .collect()
    };
    let with = |count: usize, bad: &[(usize, u16)]| -> Vec<Vec<u8>> {
        let mut elements = ordinary(count);
        for (index, bits) in bad {
            elements[*index] = bits.to_le_bytes().to_vec();
        }
        elements
    };

    let (half, quarter, nan, infinity) = (0x3F00u16, 0x3E80u16, 0x7FC0u16, 0x7F80u16);
    let mut out = Vec::new();

    for (name, count, bad) in [
        ("first", 8usize, vec![(0usize, half)]),
        ("tail_1025", 1025, vec![(1024, half)]),
        ("tail_2049", 2049, vec![(2048, nan)]),
        ("block_edge", 2048, vec![(1023, half), (1024, nan)]),
        (
            "lowest_of_three",
            3000,
            vec![(2999, quarter), (1500, 0x3FC0), (2048, infinity)],
        ),
    ] {
        out.push(scenario(
            format!("bf16_fail_{name}"),
            Operand::new("input", "bf16", &[count], &with(count, &bad)),
            (from, to, Mode::Exact),
        ));
    }

    // 128.0 is 0x4300, one above the I8 limit; 2^127 is 0x7F00, one above the I128 limit; -1.0
    // is 0xBF80, below the U128 range.
    for (name, target, bits) in [
        ("range_tail", "i8", 0x4300u16),
        ("i128_tail", "i128", 0x7F00),
        ("u128_tail", "u128", 0xBF80),
    ] {
        out.push(scenario(
            format!("bf16_fail_{name}"),
            Operand::new("input", "bf16", &[1025], &with(1025, &[(1024, bits)])),
            (from, numeric_or_half(target), Mode::Exact),
        ));
    }

    let count = 200_000;
    let late = with(
        count,
        &[(171_000, nan), (100_001, 0x3FC0), (199_999, infinity)],
    );
    out.push(
        scenario(
            "bf16_fail_late_partition".to_string(),
            Operand::new("input", "bf16", &[count], &late),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );
    out.push(
        scenario(
            "bf16_large_team".to_string(),
            Operand::new("input", "bf16", &[count], &ordinary(count)),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );

    out
}

/// Every BF16 to Bool and integer pair under every mode, then the layout, width and failure
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = targets()
        .flat_map(|to| {
            Mode::ALL
                .into_iter()
                .flat_map(move |mode| pair_scenarios(&BF16, to, mode))
        })
        .collect();

    for (from, to) in LAYOUT_PAIRS {
        out.extend(pair_layouts(from, to));
    }
    out.extend(failure_scenarios());

    out
}
