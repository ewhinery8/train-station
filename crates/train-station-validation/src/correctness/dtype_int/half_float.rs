//! The F16-source table of `cast_int` into F32, F64, BF16, C64 and C128.
//!
//! Shipped with `half_source` as `validate cast_int` rows under dtype `f16`; it
//! adds no `NUMERICS` entry. A half converts to each of these targets exactly or by one
//! rounding, and no mode rejects a value, so a target has one boundary row per mode, the layout and width rows of
//! the integer table and, for the narrowest and widest element, a large-team row. Expectations
//! come from `HalfTarget::convert` (the binary16 field layout), never from the library.

use super::{Expect, Operand, Scenario};
use crate::correctness::dtype_int::cast::attribute_bytes;
use crate::correctness::dtype_int::nan_compare::Floats;
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::oracle::int_cast_f16::HalfTarget;

fn floats(target: HalfTarget) -> Floats {
    Floats {
        format: target.format(),
        complex: target.is_complex(),
    }
}

/// One conversion of `operand` to `target` in `mode`; the result never fails.
#[allow(clippy::too_many_arguments)]
fn scenario(name: String, operand: Operand, target: HalfTarget, mode: Mode) -> Scenario {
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
        (name, "f16"),
        (vec![operand], attribute_bytes(target.name(), mode)),
        (expect, true),
    );

    // The NaN rule is `nan_compare`'s: a bfloat16 or a complex element is no single width.
    row.floats_result(floats(target))
}

/// The transposed, offset, expanded and width rows of one target in the Truncate mode, on
/// elements cycled from the boundary vector (every element converts).
fn layouts(target: HalfTarget) -> Vec<Scenario> {
    let all = boundary("f16");
    let pick = |count: usize| -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| all[index % all.len()].clone())
            .collect()
    };
    let (tag, mode) = (format!("f16_{}", target.name()), Mode::Truncate);

    let mut out = vec![
        scenario(
            format!("{tag}_view"),
            Operand::new("input", "f16", &[3, 4], &pick(12)).transposed(),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_offset"),
            Operand::new("input", "f16", &[17], &pick(17)).offset(1),
            target,
            mode,
        ),
        scenario(
            format!("{tag}_expanded"),
            Operand::new("input", "f16", &[1, 5], &pick(5)).expanded(&[4, 5]),
            target,
            mode,
        ),
    ];

    for count in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2049] {
        out.push(scenario(
            format!("{tag}_width_{count}"),
            Operand::new("input", "f16", &[count], &pick(count)),
            target,
            mode,
        ));
    }

    out
}

/// A 200,000-lane vector cycled from the boundary vector, re-run under forced schedules.
fn large_team(target: HalfTarget) -> Scenario {
    let all = boundary("f16");
    let count = 200_000;
    let elements: Vec<Vec<u8>> = (0..count)
        .map(|index| all[index % all.len()].clone())
        .collect();

    scenario(
        format!("f16_{}_large_team", target.name()),
        Operand::new("input", "f16", &[count], &elements),
        target,
        Mode::Exact,
    )
    .invariant()
}

/// Every target under every mode on the boundary vector, then the layout, width and
/// large-team rows.
pub(super) fn scenarios() -> Vec<Scenario> {
    let all = boundary("f16");
    let mut out = Vec::new();
    for target in HalfTarget::ALL {
        for mode in Mode::ALL {
            out.push(scenario(
                format!("f16_{}_{}", target.name(), mode.name()),
                Operand::new("input", "f16", &[all.len()], &all),
                target,
                mode,
            ));
        }
    }

    for target in HalfTarget::ALL {
        out.extend(layouts(target));
    }

    for target in [HalfTarget::Bf16, HalfTarget::C128] {
        out.push(large_team(target));
    }

    out
}

#[cfg(test)]
mod tests;
