//! Scenario tables of the `*_host` families that write elements: `scatter_host`,
//! `masked_scatter_host` and `set_index_host`.

use super::{Operand, Scenario};
use crate::correctness::dtype_int::grid::{self, Elements, Spec};
use crate::correctness::dtype_int::structural::{HOST_DTYPES, value_row};
use crate::correctness::dtype_int::values::pattern;
use crate::correctness::gradient_leaf::shape_numel;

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

fn scatter_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add =
        |name: &str, dim: i64, target: Operand, index: (Operand, &[i64]), source: Operand| {
            let (target_shape, target_elements) = logical(&target);
            let (source_shape, source_elements) = logical(&source);
            let index_shape = index.0.view_shape();
            let elements = grid::scatter(
                usize::try_from(dim).expect("axis"),
                (&target_shape, &target_elements),
                (&index_shape, index.1),
                (&source_shape, &source_elements),
            );

            out.push(value_row(
                name,
                dtype,
                "scatter",
                (
                    vec![target, index.0, source],
                    dim.to_le_bytes().to_vec(),
                    (target_shape, elements),
                ),
            ));
        };

    let rows = [3i64, 0, 1, 2, 2, 0];
    add(
        "dim0",
        0,
        operand("target", dtype, &[4, 3], 1),
        (Operand::indices("index", &[2, 3], &rows), &rows),
        operand("source", dtype, &[2, 3], 2),
    );
    let columns = [0i64, 3, 1, 1, 2, 0];
    add(
        "dim1",
        1,
        operand("target", dtype, &[3, 4], 3),
        (Operand::indices("index", &[3, 2], &columns), &columns),
        operand("source", dtype, &[3, 2], 4),
    );
    let repeated = [1i64, 1, 1, 0, 0, 1];
    add(
        "duplicates",
        0,
        operand("target", dtype, &[3], 5),
        (Operand::indices("index", &[6], &repeated), &repeated),
        operand("source", dtype, &[6], 6),
    );
    add(
        "transposed_source",
        0,
        operand("target", dtype, &[4, 3], 7),
        (Operand::indices("index", &[2, 3], &rows), &rows),
        operand("source", dtype, &[2, 3], 8).transposed(),
    );
    let long: Vec<i64> = (0..5000).map(|index| (index * 13 % 257) as i64).collect();
    add(
        "large_index",
        0,
        operand("target", dtype, &[257], 9),
        (Operand::indices("index", &[5000], &long), &long),
        operand("source", dtype, &[5000], 10),
    );

    out
}

fn masked_scatter_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add = |name: &str, target: Operand, mask: Operand, flags: &[bool], source: Operand| {
        let (shape, elements) = logical(&target);
        let mask_shape = mask.view_shape();
        let (_, source_elements) = logical(&source);
        let result =
            grid::masked_scatter((&shape, &elements), (&mask_shape, flags), &source_elements);

        out.push(value_row(
            name,
            dtype,
            "masked_scatter",
            (vec![target, mask, source], Vec::new(), (shape, result)),
        ));
    };

    let mixed: Vec<bool> = (0..6).map(|index| index % 3 != 1).collect();
    add(
        "contiguous",
        operand("target", dtype, &[2, 3], 1),
        Operand::flags("mask", &[2, 3], &mixed),
        &mixed,
        operand("source", dtype, &[6], 2),
    );
    let row = [true, false, true, true];
    add(
        "broadcast_mask",
        operand("target", dtype, &[3, 4], 3),
        Operand::flags("mask", &[4], &row),
        &row,
        operand("source", dtype, &[12], 4),
    );
    add(
        "transposed_target",
        operand("target", dtype, &[4, 3], 5).transposed(),
        Operand::flags(
            "mask",
            &[4, 3],
            &(0..12).map(|index| index % 2 == 0).collect::<Vec<_>>(),
        ),
        &(0..12).map(|index| index % 2 == 0).collect::<Vec<_>>(),
        operand("source", dtype, &[6], 6),
    );
    let long: Vec<bool> = (0..5000)
        .map(|index| index % 5 < 2 || index % 97 == 0)
        .collect();
    add(
        "multi_block",
        operand("target", dtype, &[5000], 7),
        Operand::flags("mask", &[5000], &long),
        &long,
        operand("source", dtype, &[5000], 8),
    );

    out
}

fn set_index_family(dtype: &'static str) -> Vec<Scenario> {
    let mut out = Vec::new();
    let mut add = |name: &str, dest: Operand, specs: &[Spec], value: Operand| {
        let (shape, elements) = logical(&dest);
        let (_, value_elements) = logical(&value);
        let result = grid::set_index((&shape, &elements), specs, &value_elements);

        out.push(value_row(
            name,
            dtype,
            "set_index",
            (
                vec![dest, value],
                grid::index_attributes(specs),
                (shape, result),
            ),
        ));
    };

    add(
        "integer_row",
        operand("dest", dtype, &[4, 3], 1),
        &[Spec::Index(2)],
        operand("value", dtype, &[3], 2),
    );
    add(
        "slice_rows",
        operand("dest", dtype, &[5, 3], 3),
        &[Spec::Slice {
            start: 1,
            end: 4,
            step: 1,
        }],
        operand("value", dtype, &[3, 3], 4),
    );
    add(
        "slice_step",
        operand("dest", dtype, &[7], 5),
        &[Spec::Slice {
            start: 1,
            end: 7,
            step: 2,
        }],
        operand("value", dtype, &[3], 6),
    );
    add(
        "row_and_columns",
        operand("dest", dtype, &[3, 6], 7),
        &[
            Spec::Index(1),
            Spec::Slice {
                start: 0,
                end: 6,
                step: 3,
            },
        ],
        operand("value", dtype, &[2], 8),
    );
    add(
        "offset_value",
        operand("dest", dtype, &[16], 9),
        &[Spec::Slice {
            start: 2,
            end: 9,
            step: 1,
        }],
        operand("value", dtype, &[7], 10).offset(3),
    );

    out
}

/// The scenarios of a writing family on every structural dtype.
pub(super) fn family(name: &str) -> Vec<Scenario> {
    HOST_DTYPES
        .into_iter()
        .flat_map(|dtype| match name {
            "scatter_host" => scatter_family(dtype),
            "masked_scatter_host" => masked_scatter_family(dtype),
            "set_index_host" => set_index_family(dtype),
            _ => Vec::new(),
        })
        .collect()
}
