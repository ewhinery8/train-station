//! The BF16-source table of `cast_int` into F32, F64, F16, C64 and C128.
//!
//! Shipped with `bf16_source` as `validate cast_int` rows under dtype `bf16`; it
//! adds no `NUMERICS` entry. A bfloat16 converts to F32 and F64 exactly, to F16 by one rounding (it
//! overflows to infinity far below its own range and its small values land on the subnormal
//! grid) and to C64 and C128 as the real value with a zero imaginary part. No mode rejects a
//! value, so a target has one boundary row per mode, the layout and width rows of the integer
//! table and, for the narrowest and widest element, a large-team row. Expectations come from
//! `Bf16Target::convert` (the bfloat16 field layout), never from the library.

use super::{Expect, Operand, Scenario};
use crate::correctness::dtype_int::cast::attribute_bytes;
use crate::correctness::dtype_int::nan_compare::Floats;
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_bf16::Bf16Target;

pub(super) fn floats(target: Bf16Target) -> Floats {
    Floats {
        format: target.format(),
        complex: target.is_complex(),
    }
}

/// Bit patterns that decide an F16 result and that the shared boundary vector does not reach:
/// 2^-25 (half the smallest F16 subnormal) with a value just below and above, every tie of the
/// first four subnormal quanta, the largest subnormal, the smallest normal and its neighbours,
/// the greatest F16 value's bfloat16 neighbours (65280 and 2^16) and a value above, each with
/// its negative.
const F16_EDGES: [u16; 20] = [
    0x32FF, 0x3300, 0x3301, 0x3340, 0x3380, 0x33C0, 0x3400, 0x3420, 0x3440, 0x3460, 0x3480, 0x387F,
    0x3880, 0x3881, 0x477F, 0x4780, 0x4781, 0x4740, 0x4400, 0x5000,
];

/// The boundary vector of `target`: the shared bfloat16 vector, and for F16 the edges above
/// that it lacks (each with its negative), without repeats.
pub(super) fn vector(target: Bf16Target) -> Vec<Vec<u8>> {
    let mut all = boundary("bf16");
    if target == Bf16Target::F16 {
        for bits in F16_EDGES {
            for edge in [bits, bits | 0x8000] {
                let element = edge.to_le_bytes().to_vec();
                if !all.contains(&element) {
                    all.push(element);
                }
            }
        }
    }

    all
}

/// One conversion of `operand` to `target` in `mode`; the result never fails.
#[allow(clippy::too_many_arguments)]
pub(super) fn scenario(name: String, operand: Operand, target: Bf16Target, mode: Mode) -> Scenario {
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
        (name, "bf16"),
        (vec![operand], attribute_bytes(target.name(), mode)),
        (expect, true),
    );

    // The NaN rule is `nan_compare`'s: an F16 or a complex element is no single F32 or F64.
    row.floats_result(floats(target))
}

/// The transposed, offset, expanded and width rows of one target in the Truncate mode, on
/// elements cycled from its boundary vector (every element converts).
fn layouts(target: Bf16Target) -> Vec<Scenario> {
    let all = vector(target);
    let pick = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| all[index % all.len()].clone())
            .collect()
    };
    let (tag, mode) = (format!("bf16_{}", target.name()), Mode::Truncate);
    let mut out = vec![
        scenario(
            format!("{tag}_view"),
            Operand::new("input", "bf16", &[3, 4], &pick(12)).transposed(),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_offset"),
            Operand::new("input", "bf16", &[17], &pick(17)).offset(1),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_expanded"),
            Operand::new("input", "bf16", &[1, 5], &pick(5)).expanded(&[4, 5]),
            target,
            mode,
        ),
    ];

    for count in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2049] {
        out.push(scenario(
            format!("{tag}_width_{count}"),
            Operand::new("input", "bf16", &[count], &pick(count)),
            target,
            mode,
        ));
    }

    out
}

/// A 200,000-lane vector cycled from the boundary vector, re-run under forced schedules.
fn large_team(target: Bf16Target) -> Scenario {
    let all = vector(target);
    let count = 200_000;
    let elements: Vec<Vec<u8>> = (0..count)
        .map(|index| all[index % all.len()].clone())
        .collect();

    scenario(
        format!("bf16_{}_large_team", target.name()),
        Operand::new("input", "bf16", &[count], &elements),
        target,
        Mode::Exact,
    )
    .invariant()
}

/// Every target under every mode on its boundary vector, then the layout, width and large-team
/// rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let mut out = Vec::new();

    for target in Bf16Target::ALL {
        let all = vector(target);
        for mode in Mode::ALL {
            out.push(scenario(
                format!("bf16_{}_{}", target.name(), mode.name()),
                Operand::new("input", "bf16", &[all.len()], &all),
                target,
                mode,
            ));
        }
    }

    for target in Bf16Target::ALL {
        out.extend(layouts(target));
    }

    for target in [Bf16Target::F16, Bf16Target::C128] {
        out.push(large_team(target));
    }

    out
}
