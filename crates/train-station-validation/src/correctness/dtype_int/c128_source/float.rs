//! The C128-source table of `cast_int` into F32, F64, F16, BF16 and C64.
//!
//! Shipped with `c128_source` as `validate cast_int` rows under dtype `c128`. A C128 converts to
//! F64 as its real component (the
//! imaginary one is dropped), to F32, F16 and BF16 by one rounding of that F64 value and to C64
//! by rounding each component on its own. No mode rejects a value, so a target has one boundary
//! row per mode, the layout and width rows of the integer table and, for the two half formats
//! and the complex one, a large-team row. Expectations come from `C128Target::convert` (the F64
//! field layout), never from the library.

#[cfg(test)]
mod tests;

use crate::correctness::dtype_int::cast::attribute_bytes;
use crate::correctness::dtype_int::nan_compare::Floats;
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::dtype_int::{Expect, Operand, Scenario};
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_c128::C128Target;

pub(super) fn floats(target: C128Target) -> Floats {
    Floats {
        format: target.format(),
        complex: target.is_complex(),
    }
}

/// Exact magnitudes, from power-of-two arithmetic, at which an F32 result changes: the greatest
/// finite value, the overflow midpoint, 2^128, every subnormal quantum tie from half the
/// smallest subnormal to the tie below the smallest normal, the smallest normal, and the ties
/// of the one-to-two and one-to-four significands.
fn f32_edges() -> Vec<f64> {
    let (top, quantum) = (2f64.powi(128), 2f64.powi(-149));
    vec![
        top - 2f64.powi(104),
        top - 2f64.powi(103),
        top,
        quantum,
        quantum / 2.0,
        quantum * 1.5,
        quantum * 2.5,
        2f64.powi(-126) - quantum,
        2f64.powi(-126) - quantum / 2.0,
        2f64.powi(-126),
        1.0 + 2f64.powi(-24),
        1.0 + 3.0 * 2f64.powi(-24),
    ]
}

/// The same for F16: the greatest finite value, 2^16 and the halfway between them, the
/// subnormal quanta ties, the greatest subnormal, the tie below the smallest normal, the
/// smallest normal and the ties above one.
fn f16_edges() -> Vec<f64> {
    let quantum = 2f64.powi(-24);
    vec![
        65504.0,
        65520.0,
        65536.0,
        quantum,
        quantum / 2.0,
        quantum * 1.5,
        quantum * 2.5,
        2f64.powi(-14) - quantum,
        2f64.powi(-14) - quantum / 2.0,
        2f64.powi(-14),
        1.0 + 2f64.powi(-11),
        1.0 + 3.0 * 2f64.powi(-11),
    ]
}

/// The same for BF16, whose exponent range is F32's: the greatest finite value and the
/// overflow midpoint, the subnormal quanta ties and the ties above one.
fn bf16_edges() -> Vec<f64> {
    let quantum = 2f64.powi(-133);
    vec![
        2f64.powi(128) - 2f64.powi(120),
        2f64.powi(128) - 2f64.powi(119),
        quantum,
        quantum / 2.0,
        quantum * 1.5,
        quantum * 2.5,
        2f64.powi(-126) - quantum,
        2f64.powi(-126) - quantum / 2.0,
        2f64.powi(-126),
        1.0 + 2f64.powi(-8),
        1.0 + 3.0 * 2f64.powi(-8),
    ]
}

/// NaN patterns of both signs with different payloads: a signalling one, a quiet one, the
/// largest and the lowest payload. Each is paired with every other as real and imaginary part.
const NAN_PATTERNS: [u64; 6] = [
    0x7FF0_0000_0000_0001,
    0x7FF8_0000_0000_0000,
    0x7FF7_FFFF_FFFF_FFFF,
    0xFFF8_0000_0000_0001,
    0xFFF0_0000_0000_0001,
    0xFFFF_FFFF_FFFF_FFFF,
];

/// The imaginary parts beside the edges above, taken in turn: no real target reads them.
const IMAGINARY_PARTS: [u64; 5] = [
    0x0000_0000_0000_0000,
    0x7FF8_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x7FEF_FFFF_FFFF_FFFF,
];

fn element(real: u64, imaginary: u64) -> Vec<u8> {
    [real.to_le_bytes(), imaginary.to_le_bytes()].concat()
}

/// Each edge, its negative and the F64 value one step either side of both: the neighbours are
/// the rows a rounding through F32 or a flushed subnormal gets wrong.
fn edge_patterns(edges: &[f64]) -> Vec<u64> {
    edges
        .iter()
        .flat_map(|edge| {
            let bits = edge.to_bits();
            [bits - 1, bits, bits + 1]
        })
        .flat_map(|bits| [bits, bits | 0x8000_0000_0000_0000])
        .collect()
}

/// The boundary vector of `target`: the shared C128 vector and every pair of NaN patterns, then
/// the rounding edges of the target's format (beside a rotating imaginary part) and, for C64,
/// the F32 edges and every F64 boundary value in the imaginary slot beside a one and a NaN real
/// part; no repeats.
pub(super) fn vector(target: C128Target) -> Vec<Vec<u8>> {
    let mut all = boundary("c128");

    for real in NAN_PATTERNS {
        for imaginary in NAN_PATTERNS {
            all.push(element(real, imaginary));
        }
    }

    let edges = match target {
        C128Target::F32 | C128Target::C64 => f32_edges(),
        C128Target::F16 => f16_edges(),
        C128Target::Bf16 => bf16_edges(),
        C128Target::F64 => Vec::new(),
    };

    for (index, real) in edge_patterns(&edges).into_iter().enumerate() {
        all.push(element(
            real,
            IMAGINARY_PARTS[index % IMAGINARY_PARTS.len()],
        ));
        if target == C128Target::C64 {
            // Each component rounds on its own: the edge in the imaginary slot too.
            all.push(element(1.0f64.to_bits(), real));
            all.push(element(NAN_PATTERNS[1], real));
        }
    }

    if target == C128Target::C64 {
        for part in boundary("f64") {
            let imaginary = u64::from_le_bytes(part.try_into().expect("an F64 element"));
            all.push(element(1.0f64.to_bits(), imaginary));
            all.push(element(NAN_PATTERNS[1], imaginary));
        }
    }

    let mut seen = std::collections::HashSet::new();
    all.retain(|candidate| seen.insert(candidate.clone()));

    all
}

/// One conversion of `operand` to `target` in `mode`; the result never fails.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(name: String, operand: Operand, target: C128Target, mode: Mode) -> Scenario {
    let bytes: Vec<u8> = operand
        .logical()
        .iter()
        .flat_map(|element| target.convert(element))
        .collect();
    let expect = Expect::Value {
        shape: operand.view_shape(),
        bytes,
    };

    let double_rounds = double_rounds(target, &operand);
    let mut row = Scenario::new(
        (name, "c128"),
        (vec![operand], attribute_bytes(target.name(), mode)),
        (expect, !double_rounds),
    );

    if double_rounds {
        // LibTorch narrows a C128 to F16 or BF16 through F32, so it
        // answers these rows differently from the single rounding the workspace contract fixes.
        row = row.divergent();
    }

    // The NaN rule is `nan_compare`'s: an F16 or a complex element is no single F32 or F64.
    row.floats_result(floats(target))
}

/// Whether some element of `operand` converts to a different F16 or BF16 value when its real
/// part is first rounded to F32 (a hardware `as f32`): the rows LibTorch answers by that double
/// rounding. No other target is affected, and the imaginary part is never read.
fn double_rounds(target: C128Target, operand: &Operand) -> bool {
    if !matches!(target, C128Target::F16 | C128Target::Bf16) {
        return false;
    }

    operand.logical().iter().any(|element| {
        let real = f64::from_bits(u64::from_le_bytes(element[..8].try_into().expect("a C128")));
        let staged = [
            f64::from(real as f32).to_le_bytes(),
            element[8..].try_into().expect("16"),
        ]
        .concat();
        target.convert(&staged) != target.convert(element)
    })
}

/// `count` elements cycled from the boundary vector of `target` (every element converts).
fn cycled(target: C128Target, count: usize) -> Vec<Vec<u8>> {
    let all = vector(target);
    (0..count)
        .map(|index| all[index % all.len()].clone())
        .collect()
}

/// The transposed, offset, expanded and width rows of one target in the Truncate mode.
fn layouts(target: C128Target) -> Vec<Scenario> {
    let (tag, mode) = (format!("c128_{}", target.name()), Mode::Truncate);
    let mut out = vec![
        scenario(
            format!("{tag}_view"),
            Operand::new("input", "c128", &[3, 4], &cycled(target, 12)).transposed(),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_offset"),
            Operand::new("input", "c128", &[17], &cycled(target, 17)).offset(1),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_expanded"),
            Operand::new("input", "c128", &[1, 5], &cycled(target, 5)).expanded(&[4, 5]),
            target,
            mode,
        ),
    ];

    for count in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2049] {
        out.push(scenario(
            format!("{tag}_width_{count}"),
            Operand::new("input", "c128", &[count], &cycled(target, count)),
            target,
            mode,
        ));
    }

    out
}

/// A 200,000-lane vector cycled from the boundary vector, re-run under forced schedules.
fn large_team(target: C128Target) -> Scenario {
    let count = 200_000;
    scenario(
        format!("c128_{}_large_team", target.name()),
        Operand::new("input", "c128", &[count], &cycled(target, count)),
        target,
        Mode::Exact,
    )
    .invariant()
}

/// Every target under every mode on its boundary vector, then the layout, width and large-team
/// rows.
pub(in super::super) fn scenarios() -> Vec<Scenario> {
    let mut out = Vec::new();

    for target in C128Target::ALL {
        let all = vector(target);
        for mode in Mode::ALL {
            out.push(scenario(
                format!("c128_{}_{}", target.name(), mode.name()),
                Operand::new("input", "c128", &[all.len()], &all),
                target,
                mode,
            ));
        }
    }

    for target in C128Target::ALL {
        out.extend(layouts(target));
    }

    for target in [C128Target::F16, C128Target::Bf16, C128Target::C64] {
        out.push(large_team(target));
    }

    out
}
