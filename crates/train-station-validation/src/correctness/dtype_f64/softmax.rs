//! Dtyped row boundaries, masked logits, live layouts and nonuniform seeded derivatives.

use super::{Operand, Scenario};

#[allow(
    clippy::too_many_arguments,
    reason = "Each fixture binds its operation, label, operand and signed axis."
)]
fn row(family: &str, name: &str, input: Operand, axis: i64) -> Vec<Scenario> {
    let count = input.wide_operand().values.len();
    let seed = (0..count)
        .map(|index| [-0.5, 2.0, 0.0][index % 3])
        .collect();
    let attributes = axis.to_le_bytes().to_vec();

    vec![
        Scenario::forward(name, vec![input.clone()]).with_attributes(attributes.clone()),
        Scenario::vjp(family, name, vec![input.tracked()])
            .with_attributes(attributes)
            .seeded(seed),
    ]
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for count in [0, 1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1025, 16385] {
        rows.extend(row(
            family,
            &format!("width_{count}"),
            Operand::wide("input", &[count], vec![0.0; count]),
            -1,
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0]),
        ("negative_infinity", vec![f64::NEG_INFINITY; 3]),
        ("positive_infinity", vec![0.0, f64::INFINITY]),
        ("nan", vec![0.0, f64::NAN]),
        ("large_offset", vec![1.0e300; 3]),
        ("negative_huge", vec![-1.0e300; 3]),
        ("overflowing_shift", vec![-f64::MAX, f64::MAX, 0.0]),
        ("wide_precision", vec![1.0 + 2.0f64.powi(-35), -1.0, 0.0]),
        ("singleton_subnormal", vec![f64::from_bits(1)]),
        ("nonconstant", vec![2.0, -3.0, 0.5, -1.25]),
        ("masked", vec![f64::NEG_INFINITY, 0.0, 0.0]),
        ("masked_blocks", {
            let mut values = vec![f64::NEG_INFINITY; 3072];
            values[1030] = 2.0;
            values[2500] = 1.0;
            values
        }),
    ] {
        rows.extend(row(
            family,
            name,
            Operand::wide("input", &[values.len()], values),
            0,
        ));
    }

    rows.extend(row(
        family,
        "rows",
        Operand::wide("input", &[3, 33], vec![0.0; 99]),
        1,
    ));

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
            family,
            name,
            input,
            if name == "transposed" { 0 } else { 1 },
        ));
    }

    rows.extend(row(
        family,
        "empty_rows",
        Operand::wide("input", &[2, 0], vec![]),
        1,
    ));
    rows.extend(row(
        family,
        "zero_rows",
        Operand::wide("input", &[0, 3], vec![]),
        1,
    ));
    rows.extend(row(
        family,
        "scalar",
        Operand::wide("input", &[], vec![-2.0]),
        0,
    ));
    rows.extend(row(
        family,
        "n10_heap_rank",
        Operand::wide("input", &[2, 1, 2, 1, 2, 1, 2, 1, 2], vec![0.0; 32]),
        -1,
    ));
    rows.extend(row(
        family,
        "n10_large_empty",
        Operand::wide("input", &[1 << 30, 1 << 30, 0], vec![]),
        -1,
    ));

    rows
}

#[cfg(test)]
mod tests;
