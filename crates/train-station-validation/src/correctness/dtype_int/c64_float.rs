//! The C64-source table of `cast_int` into F32, F64, F16, BF16 and C128.
//!
//! Shipped with `c64_source` as `validate cast_int` rows under dtype `c64`.
//! A C64 converts to F32 and F64 as its real component (the imaginary one is dropped), to F16 and
//! BF16 by one rounding of that real value, and to C128 as two exact components. No mode rejects
//! a value, so a target has one boundary row per mode, the layout and width rows of the integer
//! table and, for the three narrowest and the widest element, a large-team row. Expectations
//! come from `C64Target::convert` (the F32 field layout), never from the library.

#[cfg(test)]
mod tests;

use super::{Expect, Operand, Scenario};
use crate::correctness::dtype_int::cast::attribute_bytes;
use crate::correctness::dtype_int::nan_compare::Floats;
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c64::C64Target;

pub(super) fn floats(target: C64Target) -> Floats {
    Floats {
        format: target.format(),
        complex: target.is_complex(),
    }
}

/// Real parts, as F32 patterns, that decide an F16 result and that the shared boundary vector
/// does not reach: the greatest finite F16 value, its halfway to infinity with a pattern below
/// and above, 2^16, the F32 subnormals, half the smallest F16 subnormal (with a pattern either
/// side), the first quanta and their ties, the greatest subnormal and the halfway to the
/// smallest normal (with a pattern either side) and the smallest normal and its neighbour.
const F16_EDGES: [u32; 23] = [
    0x477F_E000,
    0x477F_EFFF,
    0x477F_F000,
    0x477F_F001,
    0x4780_0000,
    0x0000_0001,
    0x007F_FFFF,
    0x32FF_FFFF,
    0x3300_0000,
    0x3300_0001,
    0x3380_0000,
    0x33C0_0000,
    0x3400_0000,
    0x3420_0000,
    0x3420_0001,
    0x3440_0000,
    0x387F_C000,
    0x387F_DFFF,
    0x387F_E000,
    0x387F_E001,
    0x3880_0000,
    0x3880_0001,
    0x3880_2000,
];

/// Real parts that decide a BF16 result: ties and their neighbours around 1.0, the greatest
/// BF16 value and its halfway to infinity, the greatest F32, and the ties of the subnormal
/// grid up to the smallest normal.
const BF16_EDGES: [u32; 21] = [
    0x3F7F_8000,
    0x3F7F_FFFF,
    0x3F80_7FFF,
    0x3F80_8000,
    0x3F80_8001,
    0x3F81_8000,
    0x3F81_8001,
    0x7F7F_0000,
    0x7F7F_7FFF,
    0x7F7F_8000,
    0x7F7F_8001,
    0x7F7F_FFFF,
    0x0000_8000,
    0x0000_7FFF,
    0x0000_8001,
    0x0001_8000,
    0x007F_7FFF,
    0x007F_8000,
    0x007F_FFFF,
    0x0080_0000,
    0x0080_8000,
];

/// NaN patterns of both signs with different payloads: a signalling one, a quiet one, the
/// largest and the lowest payload. Each is paired with every other as real and imaginary part.
const NAN_PATTERNS: [u32; 6] = [
    0x7F80_0001,
    0x7FC0_0000,
    0x7FBF_FFFF,
    0xFFC0_0001,
    0xFF80_0001,
    0xFFFF_FFFF,
];

/// The imaginary parts beside the edges above, taken in turn: no real target reads them.
const IMAGINARY_PARTS: [u32; 5] = [
    0x0000_0000,
    0x7FC0_0000,
    0xFF80_0000,
    0x8000_0000,
    0x7F7F_FFFF,
];

fn element(real: u32, imaginary: u32) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// The boundary vector of `target`: the shared C64 vector and every pair of NaN patterns, then
/// for F16 and BF16 the edges above (each with its negative, beside a rotating imaginary part)
/// and for C128 every F32 boundary value as the imaginary part beside a one and beside a NaN
/// real part; no repeats.
pub(super) fn vector(target: C64Target) -> Vec<Vec<u8>> {
    let mut all = boundary("c64");

    for real in NAN_PATTERNS {
        for imaginary in NAN_PATTERNS {
            all.push(element(real, imaginary));
        }
    }

    let edges: &[u32] = match target {
        C64Target::F16 => &F16_EDGES,
        C64Target::Bf16 => &BF16_EDGES,
        _ => &[],
    };

    for (index, bits) in edges.iter().enumerate() {
        for (sign, real) in [(0, *bits), (1, bits | 0x8000_0000)] {
            let imaginary = IMAGINARY_PARTS[(index + sign) % IMAGINARY_PARTS.len()];
            all.push(element(real, imaginary));
        }
    }

    if target == C64Target::C128 {
        for part in boundary("f32") {
            let imaginary = u32::from_le_bytes(part.try_into().expect("an F32 element"));
            all.push(element(0x3F80_0000, imaginary));
            all.push(element(0x7FC0_0000, imaginary));
        }
    }

    let mut seen = std::collections::HashSet::new();
    all.retain(|candidate| seen.insert(candidate.clone()));

    all
}

/// One conversion of `operand` to `target` in `mode`; the result never fails.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(name: String, operand: Operand, target: C64Target, mode: Mode) -> Scenario {
    let bytes: Vec<u8> = operand
        .logical()
        .iter()
        .flat_map(|element| target.convert(element))
        .collect();
    let expect = Expect::Value {
        shape: operand.view_shape(),
        bytes,
    };

    let row = Scenario::new(
        (name, "c64"),
        (vec![operand], attribute_bytes(target.name(), mode)),
        (expect, true),
    );

    // The NaN rule is `nan_compare`'s: an F16 or a complex element is no single F32 or F64.
    row.floats_result(floats(target))
}

/// `count` elements cycled from the boundary vector of `target` (every element converts).
fn cycled(target: C64Target, count: usize) -> Vec<Vec<u8>> {
    let all = vector(target);
    (0..count)
        .map(|index| all[index % all.len()].clone())
        .collect()
}

/// The transposed, offset, expanded and width rows of one target in the Truncate mode.
fn layouts(target: C64Target) -> Vec<Scenario> {
    let (tag, mode) = (format!("c64_{}", target.name()), Mode::Truncate);
    let mut out = vec![
        scenario(
            format!("{tag}_view"),
            Operand::new("input", "c64", &[3, 4], &cycled(target, 12)).transposed(),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_offset"),
            Operand::new("input", "c64", &[17], &cycled(target, 17)).offset(1),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_expanded"),
            Operand::new("input", "c64", &[1, 5], &cycled(target, 5)).expanded(&[4, 5]),
            target,
            mode,
        ),
    ];

    for count in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2049] {
        out.push(scenario(
            format!("{tag}_width_{count}"),
            Operand::new("input", "c64", &[count], &cycled(target, count)),
            target,
            mode,
        ));
    }

    out
}

/// A 200,000-lane vector cycled from the boundary vector, re-run under forced schedules.
fn large_team(target: C64Target) -> Scenario {
    let count = 200_000;
    scenario(
        format!("c64_{}_large_team", target.name()),
        Operand::new("input", "c64", &[count], &cycled(target, count)),
        target,
        Mode::Exact,
    )
    .invariant()
}

/// Every target under every mode on its boundary vector, then the layout, width and large-team
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out = Vec::new();
    for target in C64Target::ALL {
        let all = vector(target);
        for mode in Mode::ALL {
            out.push(scenario(
                format!("c64_{}_{}", target.name(), mode.name()),
                Operand::new("input", "c64", &[all.len()], &all),
                target,
                mode,
            ));
        }
    }

    for target in C64Target::ALL {
        out.extend(layouts(target));
    }

    for target in [C64Target::F16, C64Target::Bf16, C64Target::C128] {
        out.push(large_team(target));
    }

    out
}
