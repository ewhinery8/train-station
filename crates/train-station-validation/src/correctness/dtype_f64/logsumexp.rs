//! Real logsumexp boundaries, live layouts and nonuniform seeded derivatives.

use train_station::ReduceOptions;

use super::{Operand, Scenario};

#[allow(
    clippy::too_many_arguments,
    reason = "Each fixture pairs a reduction with its explicit nonuniform VJP seed."
)]
fn row(name: &str, input: Operand, options: ReduceOptions, seed: Vec<f64>) -> Vec<Scenario> {
    let attributes = options.encode();
    vec![
        Scenario::forward(name, vec![input.clone()]).with_attributes(attributes.clone()),
        Scenario::vjp("logsumexp_f64", name, vec![input.tracked()])
            .with_attributes(attributes)
            .seeded(seed),
    ]
}

pub(super) fn scenarios(_family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for count in [0, 1, 31, 32, 33, 511, 512, 513, 1025, 16385] {
        rows.extend(row(
            &format!("width_{count}"),
            Operand::wide("input", &[count], vec![0.0; count]),
            ReduceOptions::new([], false),
            vec![-0.5],
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0]),
        ("negative_infinity", vec![f64::NEG_INFINITY; 3]),
        ("positive_infinity", vec![1.0, f64::INFINITY, -1.0]),
        ("nan", vec![1.0, f64::NAN]),
        ("large_offset", vec![1.0e300, 1.0e300]),
        ("negative_huge", vec![-1.0e300, -1.0e300]),
        ("wide_precision", vec![1.0 + 2.0f64.powi(-35), -1.0]),
        ("singleton_subnormal", vec![f64::from_bits(1)]),
        ("masked_blocks", {
            let mut values = vec![f64::NEG_INFINITY; 3072];
            values[1030] = 2.0;
            values[2500] = 1.0;
            values
        }),
    ] {
        rows.extend(row(
            name,
            Operand::wide("input", &[values.len()], values),
            ReduceOptions::new([0], false),
            vec![1.5],
        ));
    }

    for keepdim in [false, true] {
        rows.extend(row(
            &format!("rows_keepdim{keepdim}"),
            Operand::wide("input", &[3, 33], vec![0.0; 99]),
            ReduceOptions::new([-1], keepdim),
            vec![-0.5, 1.5, 0.0],
        ));
        rows.extend(row(
            &format!("multiple_axes_keepdim{keepdim}"),
            Operand::wide("input", &[2, 3, 4], vec![0.0; 24]),
            ReduceOptions::new([0, -1], keepdim),
            vec![-0.5, 1.5, 0.0],
        ));
    }

    for (name, input) in [
        (
            "offset",
            Operand::wide("input", &[3, 33], vec![0.0; 99]).offset(3),
        ),
        (
            "transposed",
            Operand::wide("input", &[3, 33], vec![0.0; 99]).transposed(),
        ),
        (
            "expanded",
            Operand::wide("input", &[1, 33], vec![0.0; 33]).expanded(&[3, 33]),
        ),
    ] {
        rows.extend(row(
            name,
            input,
            ReduceOptions::new([1], false),
            vec![-0.5, 1.5, 0.0],
        ));
    }

    rows.extend(row(
        "empty_rows",
        Operand::wide("input", &[2, 0], vec![]),
        ReduceOptions::new([1], false),
        vec![-0.5, 1.5],
    ));
    rows.extend(row(
        "zero_output",
        Operand::wide("input", &[0, 3], vec![]),
        ReduceOptions::new([1], false),
        vec![],
    ));
    rows.extend(row(
        "scalar",
        Operand::wide("input", &[], vec![-2.0]),
        ReduceOptions::new([], false),
        vec![-0.5],
    ));

    for keepdim in [false, true] {
        rows.extend(row(
            &format!("n10_heap_rank_keepdim{keepdim}"),
            Operand::wide("input", &[2, 1, 2, 1, 2, 1, 2, 1, 2], vec![0.0; 32]),
            ReduceOptions::new([0, 4, -1], keepdim),
            vec![-0.5, 1.5, 0.0, -1.0],
        ));
    }

    rows.extend(row(
        "n10_large_empty",
        Operand::wide("input", &[1 << 30, 1 << 30, 0], vec![]),
        ReduceOptions::new([0, 1], false),
        vec![],
    ));

    rows
}

#[cfg(test)]
mod tests;
