//! Scenario tables of the `*_host` families that move or select elements: `contiguous_host`,
//! `copy_host`, `stack_host`, `concatenate_host`, `compact_host`, `gather_host`,
//! `index_select_host` and `masked_select_host`. Each runs on Bool and every integer dtype; the
//! expectation is index arithmetic on the logical operands (see `grid`). Joins and compact
//! also cover F64, half and complex representations.

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::grid::{self, Elements};
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

/// Dtypes of the structural families: Bool and the ten integers.
pub(super) const HOST_DTYPES: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// A value row: the expectation, and the reference comparison when LibTorch answers.
#[allow(clippy::too_many_arguments)]
pub(super) fn value_row(
    name: &str,
    dtype: &'static str,
    operation: &str,
    body: (Vec<Operand>, Vec<u8>, (Vec<usize>, Elements)),
) -> Scenario {
    let (operands, attributes, (shape, elements)) = body;
    Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (operands, attributes),
        (
            Expect::Value {
                shape,
                bytes: elements.concat(),
            },
            libtorch_answers(operation, dtype),
        ),
    )
}

#[allow(clippy::too_many_arguments)]
fn operand(name: &str, dtype: &str, shape: &[usize], seed: u64) -> Operand {
    Operand::new(
        name,
        dtype,
        shape,
        &pattern(dtype, shape_numel(shape), seed),
    )
}

fn logical(operand: &Operand) -> (Vec<usize>, Elements) {
    (operand.view_shape(), operand.logical())
}

/// The dest operand of the copy families: the source is what is read.
fn destination(dtype: &str, shape: &[usize]) -> Operand {
    let count = shape_numel(shape);
    Operand::new(
        "dest",
        dtype,
        shape,
        &vec![vec![0; numeric_or_half(dtype).width()]; count],
    )
}

/// Scenarios of `contiguous_host` and `copy_host`: the source's logical content.
fn copy_family(dtype: &'static str) -> Vec<Scenario> {
    let sources: Vec<(String, Operand)> = vec![
        ("plain".to_string(), operand("source", dtype, &[6], 1)),
        (
            "transposed".to_string(),
            operand("source", dtype, &[3, 4], 2).transposed(),
        ),
        (
            "tiles".to_string(),
            operand("source", dtype, &[33, 65], 3).transposed(),
        ),
        (
            "offset".to_string(),
            operand("source", dtype, &[17], 4).offset(1),
        ),
        (
            "expanded".to_string(),
            operand("source", dtype, &[1, 5], 5).expanded(&[4, 5]),
        ),
        ("empty".to_string(), operand("source", dtype, &[0, 3], 6)),
        ("large".to_string(), operand("source", dtype, &[70_001], 7)),
    ]
    .into_iter()
    .chain([3usize, 15, 16, 17].map(|count| {
        (
            format!("width_{count}"),
            operand("source", dtype, &[count], 20 + count as u64),
        )
    }))
    .collect();

    sources
        .into_iter()
        .map(|(name, source)| {
            let (shape, elements) = logical(&source);
            value_row(
                &name,
                dtype,
                "copy",
                (
                    vec![destination(dtype, &shape), source],
                    Vec::new(),
                    (shape, elements),
                ),
            )
        })
        .collect()
}

fn compact_family(dtype: &'static str) -> Vec<Scenario> {
    [
        ("plain", operand("input", dtype, &[6], 1)),
        (
            "transposed",
            operand("input", dtype, &[3, 4], 2).transposed(),
        ),
        ("offset", operand("input", dtype, &[17], 3).offset(1)),
        (
            "expanded",
            operand("input", dtype, &[1, 5], 4).expanded(&[4, 5]),
        ),
        ("empty", operand("input", dtype, &[0, 2], 5)),
    ]
    .into_iter()
    .map(|(name, input)| {
        let content = logical(&input);
        value_row(name, dtype, "compact", (vec![input], Vec::new(), content))
    })
    .collect()
}

fn axis_attribute(dim: i64) -> Vec<u8> {
    dim.to_le_bytes().to_vec()
}

fn join_family(dtype: &'static str, stacked: bool) -> Vec<Scenario> {
    let operation = if stacked { "stack" } else { "concatenate" };
    let mut out = Vec::new();
    let mut add = |name: &str, dim: i64, inputs: Vec<Operand>| {
        let parts: Vec<(Vec<usize>, Elements)> = inputs.iter().map(logical).collect();
        let borrowed: Vec<(&[usize], &Elements)> = parts
            .iter()
            .map(|(shape, elements)| (shape.as_slice(), elements))
            .collect();

        let axis = usize::try_from(if dim < 0 {
            dim + borrowed[0].0.len() as i64 + i64::from(stacked)
        } else {
            dim
        })
        .expect("axis");

        let joined = grid::join(axis, &borrowed, stacked);
        out.push(value_row(
            name,
            dtype,
            operation,
            (inputs, axis_attribute(dim), joined),
        ));
    };

    if stacked {
        let part = |name: &str, seed| operand(name, dtype, &[2, 3], seed);
        add("dim0", 0, vec![part("a", 1), part("b", 2), part("c", 3)]);
        add("dim_last", -1, vec![part("a", 4), part("b", 5)]);
        add("dim1", 1, vec![part("a", 6), part("b", 7), part("c", 8)]);
        add(
            "transposed_inputs",
            0,
            vec![
                operand("a", dtype, &[3, 2], 9).transposed(),
                operand("b", dtype, &[3, 2], 10).transposed(),
            ],
        );
        add(
            "offset_inputs",
            0,
            vec![
                operand("a", dtype, &[5], 11).offset(2),
                operand("b", dtype, &[5], 12).offset(1),
            ],
        );
        add(
            "vectors",
            0,
            vec![
                operand("a", dtype, &[17], 13),
                operand("b", dtype, &[17], 14),
            ],
        );
    } else {
        add(
            "dim1",
            1,
            vec![
                operand("a", dtype, &[2, 1], 1),
                operand("b", dtype, &[2, 2], 2),
                operand("c", dtype, &[2, 3], 3),
            ],
        );
        add(
            "dim0",
            0,
            vec![
                operand("a", dtype, &[1, 3], 4),
                operand("b", dtype, &[2, 3], 5),
            ],
        );
        add(
            "dim_last",
            -1,
            vec![
                operand("a", dtype, &[3, 2], 6),
                operand("b", dtype, &[3, 5], 7),
            ],
        );
        add(
            "transposed_inputs",
            1,
            vec![
                operand("a", dtype, &[3, 2], 8).transposed(),
                operand("b", dtype, &[3, 2], 9).transposed(),
            ],
        );
        add(
            "offset_inputs",
            0,
            vec![
                operand("a", dtype, &[5], 10).offset(2),
                operand("b", dtype, &[4], 11).offset(1),
            ],
        );
        add(
            "vectors",
            0,
            vec![
                operand("a", dtype, &[16], 12),
                operand("b", dtype, &[17], 13),
            ],
        );
    }

    out
}

fn gather_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add = |name: &str, dim: i64, source: Operand, index: Operand, values: &[i64]| {
        let (source_shape, source_elements) = logical(&source);
        let index_shape = index.view_shape();

        let elements = grid::gather(
            usize::try_from(dim).expect("axis"),
            (&source_shape, &source_elements),
            (&index_shape, values),
        );

        out.push(value_row(
            name,
            dtype,
            "gather",
            (
                vec![source, index],
                axis_attribute(dim),
                (index_shape, elements),
            ),
        ));
    };

    add(
        "dim0",
        0,
        operand("source", dtype, &[4, 3], 1),
        Operand::indices("index", &[2, 3], &[3, 0, 1, 2, 2, 0]),
        &[3, 0, 1, 2, 2, 0],
    );
    add(
        "dim1",
        1,
        operand("source", dtype, &[3, 4], 2),
        Operand::indices("index", &[3, 2], &[0, 3, 1, 1, 2, 0]),
        &[0, 3, 1, 1, 2, 0],
    );
    add(
        "transposed_source",
        0,
        operand("source", dtype, &[4, 3], 3).transposed(),
        Operand::indices("index", &[2, 3], &[0, 1, 3, 2, 2, 1]),
        &[0, 1, 3, 2, 2, 1],
    );
    add(
        "vector",
        0,
        operand("source", dtype, &[17], 4),
        Operand::indices("index", &[9], &[16, 0, 7, 7, 3, 16, 1, 15, 2]),
        &[16, 0, 7, 7, 3, 16, 1, 15, 2],
    );
    let wide: Vec<i64> = (0..5000).map(|index| (index * 7 % 301) as i64).collect();
    add(
        "large_index",
        0,
        operand("source", dtype, &[301], 5),
        Operand::indices("index", &[5000], &wide),
        &wide,
    );

    out
}

fn index_select_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add = |name: &str, dim: i64, source: Operand, indices: &[i64]| {
        let (shape, elements) = logical(&source);
        let selected = grid::index_select(
            usize::try_from(dim).expect("axis"),
            (&shape, &elements),
            indices,
        );

        out.push(value_row(
            name,
            dtype,
            "index_select",
            (
                vec![source, Operand::indices("index", &[indices.len()], indices)],
                axis_attribute(dim),
                selected,
            ),
        ));
    };

    add(
        "dim0_rows",
        0,
        operand("source", dtype, &[5, 3], 1),
        &[4, 0, 0, 2],
    );
    add(
        "dim1_columns",
        1,
        operand("source", dtype, &[3, 5], 2),
        &[4, 4, 1, 0],
    );
    add(
        "transposed_source",
        0,
        operand("source", dtype, &[5, 3], 3).transposed(),
        &[2, 0, 1],
    );
    add(
        "vector",
        0,
        operand("source", dtype, &[17], 4),
        &[16, 0, 8, 8, 1],
    );
    let many: Vec<i64> = (0..4000).map(|index| (index * 11 % 129) as i64).collect();
    add(
        "large_index",
        0,
        operand("source", dtype, &[129, 3], 5),
        &many,
    );

    out
}

fn masked_select_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add = |name: &str, source: Operand, mask: Operand, flags: &[bool]| {
        let (shape, elements) = logical(&source);
        let mask_shape = mask.view_shape();
        let selected = grid::masked_select((&shape, &elements), (&mask_shape, flags));
        let length = selected.len();

        out.push(value_row(
            name,
            dtype,
            "masked_select",
            (vec![source, mask], Vec::new(), (vec![length], selected)),
        ));
    };

    let mixed: Vec<bool> = (0..6).map(|index| index % 3 != 1).collect();
    add(
        "contiguous",
        operand("source", dtype, &[2, 3], 1),
        Operand::flags("mask", &[2, 3], &mixed),
        &mixed,
    );
    add(
        "all_true",
        operand("source", dtype, &[5], 2),
        Operand::flags("mask", &[5], &[true; 5]),
        &[true; 5],
    );
    add(
        "all_false",
        operand("source", dtype, &[5], 3),
        Operand::flags("mask", &[5], &[false; 5]),
        &[false; 5],
    );

    let row = [true, false, true, true];
    add(
        "broadcast_mask",
        operand("source", dtype, &[3, 4], 4),
        Operand::flags("mask", &[4], &row),
        &row,
    );
    add(
        "transposed_source",
        operand("source", dtype, &[4, 3], 5).transposed(),
        Operand::flags(
            "mask",
            &[4, 3],
            &(0..12).map(|index| index % 2 == 0).collect::<Vec<_>>(),
        ),
        &(0..12).map(|index| index % 2 == 0).collect::<Vec<_>>(),
    );

    let long: Vec<bool> = (0..5000)
        .map(|index| index % 5 < 2 || index % 97 == 0)
        .collect();
    add(
        "multi_block",
        operand("source", dtype, &[5000], 6),
        Operand::flags("mask", &[5000], &long),
        &long,
    );

    out
}

fn join_edges(dtype: &'static str, family: &str) -> Scenario {
    let elements = boundary(dtype);
    let length = elements.len();
    let input = Operand::new("edge", dtype, &[length], &elements);

    let (inputs, shape, values) = match family {
        "compact_host" => (vec![input], vec![length], elements),
        "stack_host" => (
            vec![input, Operand::new("other", dtype, &[length], &elements)],
            vec![length, 2],
            elements
                .into_iter()
                .flat_map(|value| [value.clone(), value])
                .collect(),
        ),
        _ => (
            vec![Operand::new("empty", dtype, &[0], &[]), input],
            vec![length],
            elements,
        ),
    };

    let operation = family.strip_suffix("_host").expect("join family");
    let attributes = if family == "compact_host" {
        Vec::new()
    } else {
        axis_attribute(-1)
    };

    value_row(
        "special_values",
        dtype,
        operation,
        (inputs, attributes, (shape, values)),
    )
}

/// The scenarios of a moving or selecting family on every structural dtype.
pub(super) fn family(name: &str) -> Vec<Scenario> {
    let dtypes = if matches!(name, "stack_host" | "concatenate_host" | "compact_host") {
        HOST_DTYPES
            .into_iter()
            .chain(["f64", "f16", "bf16", "c64", "c128"])
            .collect::<Vec<_>>()
    } else {
        HOST_DTYPES.to_vec()
    };

    dtypes
        .into_iter()
        .flat_map(|dtype| {
            let mut rows = match name {
                "contiguous_host" | "copy_host" => copy_family(dtype),
                "compact_host" => compact_family(dtype),
                "stack_host" => join_family(dtype, true),
                "concatenate_host" => join_family(dtype, false),
                "gather_host" => gather_family(dtype),
                "index_select_host" => index_select_family(dtype),
                "masked_select_host" => masked_select_family(dtype),
                _ => Vec::new(),
            };

            if matches!(dtype, "f64" | "f16" | "bf16" | "c64" | "c128") {
                rows.push(join_edges(dtype, name));
                rows = rows.into_iter().map(Scenario::invariant).collect();
            }

            rows
        })
        .collect()
}
