//! The scenario rows of one binary integer operation: vector, boundary-length, related-operand
//! and named-edge rows over every dtype.

use super::{Op, Operand, Scenario, scenario, value_of};
use crate::correctness::dtype_int::grid::Elements;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::dtype_int::{edges, fallible, mixed, structural};
use crate::correctness::oracle::int_cast::{Class, numeric};
use crate::correctness::oracle::int_exact::Wide;

/// Elements `0..count` of the left operand, and a right operand that equals it, differs by one
/// either way, or is unrelated, in rotation: comparisons see every ordering.
fn related(dtype: &str, count: usize, seed: u64) -> (Elements, Elements) {
    let entry = numeric(dtype);
    let left = pattern(dtype, count, seed);
    let other = pattern(dtype, count, seed + 1);
    let spec = entry.int_spec().expect("an integer dtype");
    let step = |element: &[u8], delta: i128| -> Vec<u8> {
        if entry.class == Class::Bool {
            return vec![u8::from(element[0] == 0)];
        }
        value_of(entry, element)
            .add(Wide::from_i128(delta))
            .to_bytes(spec)
    };

    let right = (0..count)
        .map(|index| match index % 4 {
            0 => left[index].clone(),
            1 => step(&left[index], 1),
            2 => step(&left[index], -1),
            _ => other[index].clone(),
        })
        .collect();

    (left, right)
}

fn vector(name: &str, dtype: &str, elements: &Elements) -> Operand {
    Operand::new(name, dtype, &[elements.len()], elements)
}

/// Lengths one below, at and one above each vector boundary of the AVX2 lane (32, 64, 128 bytes)
/// and of the baseline lane (16 bytes), in elements of `width` bytes, plus the tiny lengths.
fn boundary_lengths(width: usize) -> Vec<usize> {
    let mut lengths = vec![1, 3];

    for bytes in [16, 32, 64, 128] {
        let edge = (bytes / width).max(1);
        lengths.extend([edge.saturating_sub(1), edge, edge + 1]);
    }
    lengths.retain(|length| *length > 0);
    lengths.sort_unstable();
    lengths.dedup();

    lengths
}

/// The rows of one operation on one dtype.
fn dtype_rows(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    let edges = boundary(dtype);

    // The operands the operation accepts as its second operand; the rejected pairs have rows
    // of their own (`fallible`). Operations that reject nothing take every value.
    let safe = |elements: &Elements| -> Elements {
        if op.divides() || op.shifts() {
            fallible::safe_operand(op, dtype, elements)
        } else {
            elements.clone()
        }
    };

    if entry.class == Class::Bool && !op.takes_bool() {
        // The operation has no Bool form: one row for the typed error.
        return vec![scenario(
            op,
            "bool_operands",
            Operand::new("left", dtype, &[edges.len(), 1], &edges),
            Operand::new("right", dtype, &[1, edges.len()], &edges),
        )];
    }

    let mut out = Vec::new();
    // A shift accepts every count: its grid pairs every edge value with every edge count.
    let right_edges = if op.shifts() {
        edges.clone()
    } else {
        safe(&edges)
    };

    out.push(scenario(
        op,
        "boundary_pairs",
        Operand::new("left", dtype, &[edges.len(), 1], &edges),
        Operand::new("right", dtype, &[1, right_edges.len()], &right_edges),
    ));

    for length in boundary_lengths(entry.width()) {
        let (left, right) = related(dtype, length, 3 + length as u64);
        out.push(scenario(
            op,
            &format!("tail_{length}"),
            vector("left", dtype, &left),
            vector("right", dtype, &safe(&right)),
        ));
    }

    let (left, right) = related(dtype, 35, 40);
    let right = safe(&right);
    let grid = |name: &str, elements: &Elements, shape: &[usize]| {
        Operand::new(name, dtype, shape, &elements[..shape.iter().product()])
    };

    out.extend([
        scenario(
            op,
            "row_broadcast",
            grid("left", &left, &[5, 7]),
            grid("right", &right, &[7]),
        ),
        scenario(
            op,
            "scalar_right",
            grid("left", &left, &[4, 6]),
            grid("right", &right, &[]),
        ),
        scenario(
            op,
            "scalar_left",
            grid("left", &left, &[]),
            grid("right", &right, &[3, 5]),
        ),
        scenario(
            op,
            "transposed",
            grid("left", &left, &[5, 7]).transposed(),
            grid("right", &right, &[5, 7]),
        ),
        scenario(
            op,
            "both_transposed",
            grid("left", &left, &[5, 7]).transposed(),
            grid("right", &right, &[5, 7]).transposed(),
        ),
        scenario(
            op,
            "offset",
            grid("left", &left, &[17]).offset(3),
            grid("right", &right, &[17]),
        ),
        scenario(
            op,
            "expanded",
            grid("left", &left, &[1, 5]).expanded(&[6, 5]),
            grid("right", &right, &[6, 5]),
        ),
        scenario(
            op,
            "empty",
            Operand::new("left", dtype, &[0, 3], &[]),
            grid("right", &right, &[3]),
        ),
    ]);

    // Team schedules: enough traffic for 2 and 4 workers at every width, and the invariance
    // sweep forces each on every lane that serves the call.
    let (left, right) = related(dtype, 100_003, 77);
    out.push(
        scenario(
            op,
            "large",
            vector("left", dtype, &left),
            vector("right", dtype, &safe(&right)),
        )
        .invariant(),
    );
    out.extend(named_edges(op, dtype));

    if matches!(
        op,
        Op::Maximum
            | Op::Minimum
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::DivTrunc
            | Op::DivFloor
            | Op::Rem
            | Op::FloorRem
    ) {
        out.extend(edges::rows(op, dtype));
    }
    out.extend(fallible::rows(op, dtype));

    out
}

/// Rows the step names: the values where a wrap, a float intermediate or a signed reading goes
/// wrong.
fn named_edges(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let element = |value: i128| -> Vec<u8> {
        let entry = numeric(dtype);
        Wide::from_i128(value).to_bytes(entry.int_spec().expect("an integer dtype"))
    };
    let pair = |name: &str, left: &[i128], right: &[i128]| {
        let operand = |side: &str, values: &[i128]| {
            Operand::new(
                side,
                dtype,
                &[values.len()],
                &values
                    .iter()
                    .map(|value| element(*value))
                    .collect::<Vec<_>>(),
            )
        };
        scenario(op, name, operand("left", left), operand("right", right))
    };

    match (op, dtype) {
        (Op::Add, "u8") => vec![pair("u8_255_plus_1", &[255, 0, 128], &[1, 255, 128])],
        (Op::Sub, "i8") => vec![pair("i8_min_minus_1", &[-128, 127, 0], &[1, -1, -128])],
        (Op::Add, "i64") => vec![pair(
            "i64_max_plus_1",
            &[i128::from(i64::MAX), i128::from(i64::MIN)],
            &[1, -1],
        )],
        (_, "i64") => vec![pair(
            "pow53_plus_1",
            &[(1 << 53) + 1, (1 << 53) + 1, -(1 << 53) - 1],
            &[1 << 53, (1 << 53) + 1, -(1 << 53)],
        )],
        _ => Vec::new(),
    }
}

/// Every row of the binary families for `op`, one dtype after another.
pub(in crate::correctness::dtype_int) fn family(op: Op) -> Vec<Scenario> {
    if op == Op::Not {
        return fallible::not_family();
    }

    let mut out = Vec::new();

    for dtype in structural::HOST_DTYPES {
        out.extend(dtype_rows(op, dtype));
    }
    out.extend(mixed::rows(op));

    out
}
