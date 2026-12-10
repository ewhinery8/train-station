//! The C64-source table of `cast_int` into Bool and the ten integers.
//!
//! Built from the shipped table's constructors (`pair_scenarios`, `pair_layouts`) on the complex
//! oracle class and shipped as `validate cast_int` rows under dtype `c64`. An element is two F32
//! components, the real part first. Every integer target
//! reads the real part and never examines the imaginary one; Bool reads both. The float and
//! complex targets belong to the `c64_float` table.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::cast::{pair_layouts, pair_scenarios, scenario};
use crate::correctness::dtype_int::half_source::targets;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c64::C64;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

/// The F32 pattern of a quiet NaN, the imaginary part of every ordinary element below: an
/// integer target must not look at it.
const QUIET_NAN: u32 = 0x7FC0_0000;

/// A C64 element from the bit patterns of its two components.
pub(super) fn c64_element(real: u32, imaginary: u32) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// A whole number below 2^24 (exact in F32) as the real part, beside a NaN imaginary part.
pub(super) fn c64_integer(value: u32) -> Vec<u8> {
    c64_element((value as f32).to_bits(), QUIET_NAN)
}

/// Layout pairs: an integer, a narrow unsigned, Bool, the two widest integers and a narrow
/// signed.
pub(super) const LAYOUT_PAIRS: [(&str, &str); 6] = [
    ("c64", "i32"),
    ("c64", "u8"),
    ("c64", "bool"),
    ("c64", "i128"),
    ("c64", "u128"),
    ("c64", "i8"),
];

/// Exact failures at the first element, the last of a block tail and in a late partition,
/// beside the plain large-team row; every row to I32 except the range failures to I8, I128 and
/// U128 and the Bool failure that only the imaginary part causes.
fn failure_scenarios() -> Vec<Scenario> {
    let (from, to) = (&C64, numeric_or_half("i32"));
    let ordinary = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| c64_integer((index % 100) as u32))
            .collect()
    };
    let with = |count: usize, bad: &[(usize, u32, u32)]| -> Vec<Vec<u8>> {
        let mut elements = ordinary(count);
        for (index, real, imaginary) in bad {
            elements[*index] = c64_element(*real, *imaginary);
        }
        elements
    };

    let (half, quarter, one_and_half) = (0x3F00_0000u32, 0x3E80_0000u32, 0x3FC0_0000u32);
    let (nan, infinity, zero) = (QUIET_NAN, 0x7F80_0000u32, 0u32);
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
            format!("c64_fail_{name}"),
            Operand::new("input", "c64", &[count], &with(count, &bad)),
            (from, to, Mode::Exact),
        ));
    }

    // 128.0 is 0x43000000, one above the I8 limit; 2^127 is 0x7F000000, one above the I128
    // limit; -1.0 is 0xBF800000, below the U128 range.
    for (name, target, real) in [
        ("range_tail", "i8", 0x4300_0000u32),
        ("i128_tail", "i128", 0x7F00_0000),
        ("u128_tail", "u128", 0xBF80_0000),
    ] {
        out.push(scenario(
            format!("c64_fail_{name}"),
            Operand::new("input", "c64", &[1025], &with(1025, &[(1024, real, zero)])),
            (from, numeric_or_half(target), Mode::Exact),
        ));
    }

    // Bool in Exact: every lane is a clean 0 or 1 with a zero imaginary part but the tail,
    // where a real zero has an imaginary one (the real part alone is acceptable).
    let booleans: Vec<Vec<u8>> = (0..1025)
        .map(|index| c64_element(u32::from(index % 2 == 1) * 0x3F80_0000, 0))
        .collect();
    let mut tail = booleans.clone();
    tail[1024] = c64_element(0, 0x3F80_0000);
    out.push(scenario(
        "c64_fail_bool_imaginary_tail".to_string(),
        Operand::new("input", "c64", &[1025], &tail),
        (from, numeric_or_half("bool"), Mode::Exact),
    ));
    out.push(scenario(
        "c64_bool_exact_clean".to_string(),
        Operand::new("input", "c64", &[1025], &booleans),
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
            "c64_fail_late_partition".to_string(),
            Operand::new("input", "c64", &[count], &late),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );
    out.push(
        scenario(
            "c64_large_team".to_string(),
            Operand::new("input", "c64", &[count], &ordinary(count)),
            (from, to, Mode::Exact),
        )
        .invariant(),
    );

    out
}

/// Every C64 to Bool and integer pair under every mode, then the layout, width and failure
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = targets()
        .flat_map(|to| {
            Mode::ALL
                .into_iter()
                .flat_map(move |mode| pair_scenarios(&C64, to, mode))
        })
        .collect();

    for (from, to) in LAYOUT_PAIRS {
        out.extend(pair_layouts(from, to));
    }
    out.extend(failure_scenarios());

    out
}
