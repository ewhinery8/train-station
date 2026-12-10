//! Scenario tables of `isnan_int`, `isinf_int` and `isfinite_int` on Bool and the ten integers,
//! and of the causal-mask path built from I64 position vectors.
//!
//! An integer is never NaN and never infinite, and every integer is finite: the expectation is a
//! constant per element and does not read the operand. The mask rows compute the visibility of
//! each query/key pair from index arithmetic alone.

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::values::pattern;
use crate::correctness::oracle::int_cast::numeric;

/// The constant a classification gives every integer: true only for `isfinite`.
fn constant(family: &str) -> u8 {
    u8::from(family == "isfinite_int")
}

#[allow(clippy::too_many_arguments)]
fn row(family: &str, name: &str, dtype: &'static str, input: Operand) -> Scenario {
    let shape = input.view_shape();
    let count: usize = shape.iter().product();
    let base = family
        .strip_suffix("_int")
        .expect("a classification family");

    Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (vec![input], Vec::new()),
        (
            Expect::Value {
                shape,
                bytes: vec![constant(family); count],
            },
            libtorch_answers(base, dtype),
        ),
    )
}

/// The rows of one classification family.
pub(super) fn family(family: &str) -> Vec<Scenario> {
    let mut out = Vec::new();

    for dtype in HOST_DTYPES {
        let width = numeric(dtype).width();
        let operand = |count: usize, seed: u64| {
            Operand::new("input", dtype, &[count], &pattern(dtype, count, seed))
        };

        let mut lengths = vec![1, 15, 16, 17, 31, 32, 33, 64 / width + 1];
        lengths.sort_unstable();
        lengths.dedup();

        for length in lengths {
            out.push(row(
                family,
                &format!("tail_{length}"),
                dtype,
                operand(length, 3),
            ));
        }

        let grid = Operand::new("input", dtype, &[3, 4], &pattern(dtype, 12, 4));
        out.extend([
            row(family, "transposed", dtype, grid.transposed()),
            row(family, "offset", dtype, operand(9, 5).offset(2)),
            row(
                family,
                "expanded",
                dtype,
                Operand::new("input", dtype, &[1, 5], &pattern(dtype, 5, 6)).expanded(&[4, 5]),
            ),
            row(
                family,
                "empty",
                dtype,
                Operand::new("input", dtype, &[0, 3], &[]),
            ),
            row(family, "large", dtype, operand(100_003, 7)).invariant(),
        ]);
    }

    out
}

/// F32 scores whose values are finite and distinct per position, as raw bytes.
fn scores(rows: usize, columns: usize) -> Operand {
    let bytes = (0..rows * columns)
        .flat_map(|index| ((index % 251) as f32 * 0.5 - 60.0).to_le_bytes())
        .collect();
    Operand::raw("scores", "f32", &[rows, columns], bytes)
}

fn positions(name: &str, start: i64, count: usize) -> Operand {
    let values: Vec<i64> = (start..start + count as i64).collect();
    Operand::indices(name, &[count], &values)
}

/// One shape of the mask: query positions `first_query..first_query + rows`, key positions
/// `0..columns`; a key is visible to a query at or after it.
fn mask_rows(name: &str, shape: (usize, usize), first_query: i64) -> [Scenario; 2] {
    let (rows, columns) = shape;
    let visible = |row: usize, column: usize| first_query + row as i64 >= column as i64;

    let mask: Vec<u8> = (0..rows * columns)
        .map(|index| u8::from(visible(index / columns, index % columns)))
        .collect();
    let filled: Vec<u8> = (0..rows * columns)
        .flat_map(|index| {
            if visible(index / columns, index % columns) {
                ((index % 251) as f32 * 0.5 - 60.0).to_le_bytes()
            } else {
                f32::NEG_INFINITY.to_le_bytes()
            }
        })
        .collect();

    let operands = || {
        vec![
            positions("rows", first_query, rows),
            positions("columns", 0, columns),
            scores(rows, columns),
        ]
    };
    let expect = |bytes: Vec<u8>| Expect::Value {
        shape: vec![rows, columns],
        bytes,
    };

    [
        Scenario::new(
            (format!("{name}_mask"), "i64"),
            (operands(), vec![0]),
            (expect(mask), false),
        ),
        Scenario::new(
            (format!("{name}_masked_fill"), "i64"),
            (operands(), vec![1]),
            (expect(filled), false),
        ),
    ]
}

/// Causal masks: square, 1024 by 1024 (a million Bool mask bytes without a host loop over them),
/// non-square both ways, and query positions that start after the first key.
pub(super) fn causal_masks() -> Vec<Scenario> {
    [
        ("n5", (5, 5), 0),
        ("n1024", (1024, 1024), 0),
        ("rows7_columns12", (7, 12), 0),
        ("rows12_columns7", (12, 7), 0),
        ("single_row", (1, 9), 0),
        ("single_column", (9, 1), 0),
        ("cache_offset", (3, 10), 7),
    ]
    .into_iter()
    .flat_map(|(name, shape, first)| mask_rows(name, shape, first))
    .collect()
}
