//! Independent wrapping prefix for Bool and integer `cumsum` and `cumprod`.
//!
//! Bool and integers through 64 bits publish `i64` and wrap there. `i128` and `u128` keep their
//! width, wrap, and stay a LibTorch reference gap. The native recipe leaves the output dtype unset.

use train_station::ErrorKind;

use super::grid;
use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::ObligationKind;
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::values::pattern;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::ForceConfig;
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::Wide;

pub(super) fn is_family(family: &str) -> bool {
    matches!(family, "cumsum_int" | "cumprod_int")
}

pub(super) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    let name = match case.family.as_str() {
        "cumsum_int" => "cumsum_int_cpu",
        "cumprod_int" => "cumprod_int_cpu",
        _ => return Vec::new(),
    };
    vec![ForceConfig::path(name, "1.0.0", true)]
}

fn published(dtype: &str) -> &'static str {
    match dtype {
        "i128" => "i128",
        "u128" => "u128",
        _ => "i64",
    }
}

fn axis_of(dim: i64, rank: usize) -> Result<usize, ()> {
    let extent = i64::try_from(rank.max(1)).map_err(|_| ())?;
    let wrapped = if dim < 0 {
        dim.checked_add(extent)
    } else {
        Some(dim)
    };
    match wrapped {
        Some(value) if value >= 0 && value < extent => Ok(value as usize),
        _ => Err(()),
    }
}

struct Prefix<'a> {
    logical: &'a [Vec<u8>],
    shape: &'a [usize],
    dtype: &'a str,
    axis: usize,
    product: bool,
}

/// Exact prefix bytes in logical order. Empty inputs publish no bytes.
fn prefix(scan: Prefix<'_>) -> Vec<u8> {
    let Prefix {
        logical,
        shape,
        dtype,
        axis,
        product,
    } = scan;
    let source = numeric(dtype).int_spec().expect("integer dtype");
    let spec = numeric(published(dtype)).int_spec().expect("integer dtype");

    if shape.iter().copied().product::<usize>() == 0 {
        return Vec::new();
    }

    if shape.is_empty() {
        let value = Wide::from_bytes(&logical[0], source.signed);
        let carry = if product {
            Wide::from_u128(1).mul(value)
        } else {
            value
        };
        return carry.wrapped(spec).to_bytes(spec);
    }

    let extent = shape[axis];
    let mut output = vec![Vec::new(); logical.len()];
    let numel = logical.len();
    for start in 0..numel {
        let mut coords = grid::unravel(start, shape);
        if coords[axis] != 0 {
            continue;
        }

        let mut carry = if product {
            Wide::from_u128(1)
        } else {
            Wide::ZERO
        };

        for index in 0..extent {
            coords[axis] = index;
            let position = grid::ravel(&coords, shape);
            let value = Wide::from_bytes(&logical[position], source.signed);

            carry = if product {
                carry.mul(value)
            } else {
                carry.add(value)
            }
            .wrapped(spec);
            output[position] = carry.to_bytes(spec);
        }
    }

    output.into_iter().flatten().collect()
}

fn value_row((family, name, dim): (&str, &str, i64), input: Operand) -> Scenario {
    let dtype = input.dtype();
    let shape = input.view_shape();
    let axis = axis_of(dim, shape.len()).expect("a legal scan axis");
    let product = family == "cumprod_int";
    let logical = input.logical();

    let bytes = prefix(Prefix {
        logical: &logical,
        shape: &shape,
        dtype,
        axis,
        product,
    });
    let reference = libtorch_answers(family.trim_end_matches("_int"), dtype);

    Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (vec![input], dim.to_le_bytes().to_vec()),
        (Expect::Value { shape, bytes }, reference),
    )
}

fn error_row(dtype: &'static str, input: Operand, dim: i64) -> Scenario {
    Scenario::new(
        (format!("{dtype}_outside"), dtype),
        (vec![input], dim.to_le_bytes().to_vec()),
        (
            Expect::Error {
                kind: ErrorKind::Index,
                index: None,
            },
            false,
        ),
    )
    .agrees()
}

fn patterned(dtype: &str, shape: &[usize], seed: u64) -> Operand {
    Operand::new(
        "input",
        dtype,
        shape,
        &pattern(dtype, shape_numel(shape), seed),
    )
}

fn tails(family: &str, dtype: &str, rows: &mut Vec<Scenario>) {
    for len in [0, 1, 3, 17, 32, 65] {
        rows.push(value_row(
            (family, &format!("tail_{len}"), 0),
            patterned(dtype, &[len], 3),
        ));
    }
}

fn views(family: &str, dtype: &str, rows: &mut Vec<Scenario>) {
    rows.push(value_row((family, "scalar", 0), patterned(dtype, &[], 4)));
    rows.push(value_row(
        (family, "negative_axis", -1),
        patterned(dtype, &[3, 4], 5),
    ));
    rows.push(value_row(
        (family, "strided_axis", 0),
        patterned(dtype, &[3, 5], 6),
    ));
    rows.push(value_row(
        (family, "offset", 0),
        patterned(dtype, &[6], 7).offset(2),
    ));
    rows.push(value_row(
        (family, "transposed", 0),
        patterned(dtype, &[2, 3], 8).transposed(),
    ));
    rows.push(value_row(
        (family, "empty_axis", 1),
        patterned(dtype, &[2, 0], 9),
    ));
    rows.push(value_row(
        (family, "teams", -1),
        patterned(dtype, &[4, 17], 10),
    ));
}

fn wrap_rows(family: &str, dtype: &str, rows: &mut Vec<Scenario>) {
    let product = family == "cumprod_int";
    let elements: Vec<Vec<u8>> = match dtype {
        "bool" => vec![vec![1], vec![1], vec![0]],
        "u64" => vec![u64::MAX.to_le_bytes().to_vec(), 2u64.to_le_bytes().to_vec()],
        "i128" if !product => vec![
            i128::MAX.to_le_bytes().to_vec(),
            1i128.to_le_bytes().to_vec(),
        ],
        "i128" => vec![
            i128::MAX.to_le_bytes().to_vec(),
            2i128.to_le_bytes().to_vec(),
        ],
        "u128" if !product => vec![
            u128::MAX.to_le_bytes().to_vec(),
            1u128.to_le_bytes().to_vec(),
        ],
        "u128" => vec![
            u128::MAX.to_le_bytes().to_vec(),
            2u128.to_le_bytes().to_vec(),
        ],
        _ => return,
    };

    let name = if dtype == "bool" {
        "bool_promote"
    } else {
        "wrap"
    };

    rows.push(value_row(
        (family, name, 0),
        Operand::new("input", dtype, &[elements.len()], &elements),
    ));
}

pub(super) fn family(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for dtype in HOST_DTYPES {
        tails(family, dtype, &mut rows);
        views(family, dtype, &mut rows);
        wrap_rows(family, dtype, &mut rows);
        rows.push(error_row(dtype, patterned(dtype, &[3, 5], 14), 2));
    }

    for row in &mut rows {
        if matches!(row.dtype, "i128" | "u128") {
            row.kind = ObligationKind::ReferenceGap;
        }
    }

    rows
}

#[cfg(test)]
mod tests;
