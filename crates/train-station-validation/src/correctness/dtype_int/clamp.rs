//! Scenario table of `clamp_int`: scalar `clamp` on all ten integers and Bool with
//! signed-64-bit whole-number bounds (Bool promotes to I64). The expectation is the exact
//! `min(max(x, low), high)` on `Wide` (a low bound above the high one gives the high one, as
//! ATen). A bound outside the dtype's range is refused on both sides; a negative `u8` bound is
//! refused here while 2.14 silently wraps it, so that row is a workspace divergence. The
//! one-sided `clamp_min` and `clamp_max` (the attribute's side byte) follow the same rules with
//! the other bound open, including U128 values above I128::MAX. Float bounds and the
//! Tensor-bound overloads are not rows of this family. Unanswerable LibTorch cells retain
//! ReferenceGap obligations beside the native-supported integer cells.

use train_station::ErrorKind;

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::correctness::dtype_int::binary::value_of;
use crate::correctness::dtype_int::fallible::lengths;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::oracle::int_cast::{Numeric, numeric};
use crate::correctness::oracle::int_exact::Wide;

const DTYPES: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// Whether `family` is `clamp_int`.
pub(super) fn is_family(family: &str) -> bool {
    family == "clamp_int"
}

/// The bounds of one row: both (`clamp`), or one with the other open (`clamp_min`, `clamp_max`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Bounds {
    Both(i128, i128),
    AtLeast(i128),
    AtMost(i128),
}

/// The attribute bytes: the two bounds as little-endian `f64` (every bound here is a whole
/// number a double holds exactly; an open side is the infinity that never binds), then the side
/// byte of a one-sided clamp.
fn attributes(bounds: Bounds) -> Vec<u8> {
    let (low, high, side) = match bounds {
        Bounds::Both(low, high) => (low as f64, high as f64, None),
        Bounds::AtLeast(low) => (low as f64, f64::INFINITY, Some(1)),
        Bounds::AtMost(high) => (f64::NEG_INFINITY, high as f64, Some(2)),
    };
    let mut bytes = [low.to_le_bytes(), high.to_le_bytes()].concat();
    bytes.extend(side);
    bytes
}

/// Bound pairs in range for `dtype`: ordinary, equal, inverted and near the dtype's own limits.
fn bounds(dtype: &str) -> Vec<Bounds> {
    let mut pairs = vec![(0, 100), (10, 10), (50, 5), (3, 120)];

    match dtype {
        "u8" => pairs.push((20, 250)),
        "u16" => pairs.push((0, (1 << 16) - 1)),
        "u32" => pairs.push((0, (1 << 32) - 1)),
        "u64" | "u128" => pairs.push((0, (1 << 63) - 1024)),
        "i8" => pairs.extend([(-100, 100), (-128, -1), (0, 127)]),
        "i16" => pairs.extend([(-100, 100), (-30000, 30000)]),
        "i32" => pairs.extend([(-100, 100), (-(1 << 30), 1 << 30)]),
        _ => pairs.extend([
            (-100, 100),
            (-(1 << 40), 1 << 40),
            (-(1 << 63), (1 << 63) - 1024),
        ]),
    }

    pairs
        .into_iter()
        .map(|(low, high)| Bounds::Both(low, high))
        .collect()
}

/// One-sided bounds in range for `dtype`: ordinary, at (or the last f64 below) the dtype's own
/// limits, and zero.
fn one_sided(dtype: &str) -> Vec<Bounds> {
    let (least, most) = match dtype {
        "u8" => (0, 255),
        "u16" => (0, (1 << 16) - 1),
        "u32" => (0, (1 << 32) - 1),
        "u64" | "u128" => (0, (1 << 63) - 1024),
        "i8" => (-128, 127),
        "i16" => (-(1 << 15), (1 << 15) - 1),
        "i32" => (-(1 << 31), (1 << 31) - 1),
        _ => (-(1 << 63), (1 << 63) - 1024),
    };

    [10, 100, 0, least, most]
        .into_iter()
        .flat_map(|bound| [Bounds::AtLeast(bound), Bounds::AtMost(bound)])
        .collect()
}

/// Bound pairs the library refuses, with whether LibTorch refuses them too: one bound past the
/// top of the range, and (`u8`) a negative bound that 2.14 wraps instead.
fn refused(dtype: &str) -> Vec<(Bounds, bool)> {
    let past = match dtype {
        "i8" => Some(1_i128 << 7),
        "u8" => Some(1 << 8),
        "i16" => Some(1 << 15),
        "u16" => Some(1 << 16),
        "i32" => Some(1 << 31),
        "u32" => Some(1 << 32),
        "i64" => Some(1 << 63),
        // Wider dtypes admit every nonnegative signed-64-bit Scalar. A value at 2^63
        // cannot be transported as an integer Scalar by this recipe.
        _ => None,
    };

    let mut rows: Vec<_> = past
        .into_iter()
        .flat_map(|past| {
            [
                (Bounds::Both(0, past), true),
                (Bounds::Both(past, past), true),
                (Bounds::AtLeast(past), true),
                (Bounds::AtMost(past), true),
            ]
        })
        .collect();

    if dtype.starts_with('u') {
        rows.push((Bounds::Both(-1, 5), false));
        rows.push((Bounds::AtLeast(-1), false));
        rows.push((Bounds::AtMost(-1), false));
    }

    rows
}

/// The element bytes of `clamp(value, low, high)` for `entry`; an open side never binds.
fn element(entry: &Numeric, value: Wide, bounds: Bounds) -> Vec<u8> {
    let entry = if entry.name == "bool" {
        numeric("i64")
    } else {
        entry
    };
    let spec = entry.int_spec().expect("an integer dtype");

    let (low, high) = match bounds {
        Bounds::Both(low, high) => (Some(low), Some(high)),
        Bounds::AtLeast(low) => (Some(low), None),
        Bounds::AtMost(high) => (None, Some(high)),
    };

    let raised = match low.map(Wide::from_i128) {
        Some(low) if value.sub(low).is_negative() => low,
        _ => value,
    };
    let clamped = match high.map(Wide::from_i128) {
        Some(high) if high.sub(raised).is_negative() => high,
        _ => raised,
    };

    clamped.to_bytes(spec)[..entry.width()].to_vec()
}

fn scenario(name: &str, input: Operand, pair: Bounds) -> Scenario {
    let entry = numeric(input.dtype());
    let bytes: Vec<u8> = input
        .logical()
        .iter()
        .flat_map(|value| element(entry, value_of(entry, value), pair))
        .collect();
    let shape = input.view_shape();
    let reference =
        libtorch_answers("clamp", entry.name) && !libtorch_refuses("clamp", entry.name, false);

    let mut scenario = Scenario::new(
        (format!("{}_{name}", entry.name), entry.name),
        (vec![input], attributes(pair)),
        (Expect::Value { shape, bytes }, reference),
    );

    if !reference {
        scenario.kind = super::ObligationKind::ReferenceGap;
    }

    scenario
}

fn rows(dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    let edges = boundary(dtype);
    let shaped = |count: usize, shape: &[usize]| {
        Operand::new("input", dtype, shape, &pattern(dtype, count, 23))
    };
    let pairs = bounds(dtype);

    let mut out: Vec<Scenario> = pairs
        .iter()
        .enumerate()
        .map(|(index, pair)| {
            scenario(
                &format!("boundary_{index}"),
                Operand::new("input", dtype, &[edges.len()], &edges),
                *pair,
            )
        })
        .collect();

    let pair = pairs[0];

    if matches!(dtype, "i64" | "u64" | "i128" | "u128") {
        let values: Vec<_> = [(1_i128 << 53) - 1, 1 << 53, (1 << 53) + 1]
            .into_iter()
            .map(|value| {
                Wide::from_i128(value).to_bytes(entry.int_spec().unwrap())[..entry.width()].to_vec()
            })
            .collect();
        out.push(scenario(
            "exact_above_f64_precision",
            Operand::new("input", dtype, &[values.len()], &values),
            Bounds::AtLeast(0),
        ));
    }

    for (index, bounds) in one_sided(dtype).into_iter().enumerate() {
        out.push(scenario(
            &format!("one_sided_{index}"),
            Operand::new("input", dtype, &[edges.len()], &edges),
            bounds,
        ));
    }
    out.push(scenario(
        "one_sided_transposed",
        shaped(35, &[5, 7]).transposed(),
        Bounds::AtLeast(10),
    ));
    out.push(scenario(
        "one_sided_empty",
        Operand::new("input", dtype, &[0, 3], &[]),
        Bounds::AtMost(10),
    ));

    for length in lengths(entry.width()) {
        out.push(scenario(
            &format!("tail_{length}"),
            shaped(length, &[length]),
            pairs[pairs.len() - 1],
        ));
    }

    out.extend([
        scenario("transposed", shaped(35, &[5, 7]).transposed(), pair),
        scenario("offset", shaped(17, &[17]).offset(3), pair),
        scenario("expanded", shaped(5, &[1, 5]).expanded(&[6, 5]), pair),
        scenario("scalar", shaped(1, &[]), pair),
        scenario("empty", Operand::new("input", dtype, &[0, 3], &[]), pair),
        scenario("large", shaped(100_003, &[100_003]), pair).invariant(),
    ]);

    for (index, (pair, torch)) in refused(dtype).into_iter().enumerate() {
        let row = Scenario::new(
            (format!("{dtype}_refused_{index}"), dtype),
            (vec![shaped(5, &[5])], attributes(pair)),
            (
                Expect::Error {
                    kind: ErrorKind::Dtype,
                    index: None,
                },
                false,
            ),
        );

        let row = if torch { row.agrees() } else { row };

        out.push(
            if !libtorch_answers("clamp", dtype) || libtorch_refuses("clamp", dtype, false) {
                Scenario {
                    kind: super::ObligationKind::ReferenceGap,
                    ..row
                }
            } else {
                row
            },
        );
    }

    out
}

/// Every row of `clamp_int`, one dtype after another.
pub(super) fn family() -> Vec<Scenario> {
    DTYPES.iter().flat_map(|dtype| rows(dtype)).collect()
}

#[cfg(test)]
mod tests;
