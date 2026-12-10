//! Typed moment fixtures, sharing the existing F64 ledger and independent DD oracle.

use train_station::VarOptions;

use super::{Operand, Scenario};

#[allow(clippy::too_many_arguments)]
fn row(
    family: &str,
    name: &str,
    input: Operand,
    options: VarOptions,
    seed: Vec<f64>,
) -> Vec<Scenario> {
    let attributes = options.encode();
    vec![
        Scenario::forward(name, vec![input.clone()]).with_attributes(attributes.clone()),
        Scenario::vjp(family, name, vec![input.tracked()])
            .with_attributes(attributes)
            .seeded(seed),
    ]
}

fn ramp(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 17) as f64 - 8.0) * 0.125)
        .collect()
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for count in [0, 1, 2, 31, 32, 33, 511, 512, 513, 1025, 16385] {
        rows.extend(row(
            family,
            &format!("width_{count}"),
            Operand::wide("input", &[count], ramp(count)),
            VarOptions::new([], false, 0),
            vec![-0.5],
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0, -0.0, 0.0]),
        ("constant", vec![2.0; 4]),
        ("nan", vec![1.0, f64::NAN, -1.0, 0.0]),
        ("infinity", vec![1.0, f64::INFINITY, -1.0, 0.0]),
        ("tiny", vec![-1.0e-150, 1.0e-150, -2.0e-150, 2.0e-150]),
        (
            "wide_precision",
            vec![1.0 + 2.0f64.powi(-35), 1.0 - 2.0f64.powi(-35), 1.0, 1.0],
        ),
        (
            "large_offset",
            vec![1.0e8 - 0.5, 1.0e8, 1.0e8 + 0.5, 1.0e8 + 1.0],
        ),
    ] {
        rows.extend(row(
            family,
            name,
            Operand::wide("input", &[values.len()], values),
            VarOptions::new([], false, 0),
            vec![-0.5],
        ));
    }

    for correction in [1, 2, 3] {
        for whole in [false, true] {
            rows.extend(row(
                family,
                &format!("dof_c{correction}_whole{whole}"),
                Operand::wide("input", &[2], vec![-1.0, 1.0]),
                VarOptions::new(if whole { vec![] } else { vec![0] }, false, correction),
                vec![1.5],
            ));
        }
    }

    for keepdim in [false, true] {
        rows.extend(row(
            family,
            &format!("rows_keepdim{keepdim}"),
            Operand::wide("input", &[3, 33], ramp(99)),
            VarOptions::new([-1], keepdim, 1),
            vec![-0.5, 1.5, 0.0],
        ));
    }

    rows.extend(row(
        family,
        "transposed",
        Operand::wide("input", &[3, 33], ramp(99)).transposed(),
        VarOptions::new([1], false, 1),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "offset",
        Operand::wide("input", &[33], ramp(33)).offset(3),
        VarOptions::new([0], false, 1),
        vec![1.5],
    ));
    rows.extend(row(
        family,
        "expanded",
        Operand::wide("input", &[1, 33], ramp(33)).expanded(&[3, 33]),
        VarOptions::new([1], false, 1),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "multiple_axes",
        Operand::wide("input", &[2, 3, 4], ramp(24)),
        VarOptions::new([0, -1], true, 1),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "empty_rows",
        Operand::wide("input", &[2, 0], vec![]),
        VarOptions::new([1], false, 1),
        vec![-0.5, 1.5],
    ));
    rows.extend(row(
        family,
        "zero_output",
        Operand::wide("input", &[0, 3], vec![]),
        VarOptions::new([1], false, 1),
        vec![],
    ));
    rows.extend(row(
        family,
        "scalar",
        Operand::wide("input", &[], vec![2.0]),
        VarOptions::new([], false, 0),
        vec![-0.5],
    ));

    for keepdim in [false, true] {
        rows.extend(row(
            family,
            &format!("n10_heap_rank_keepdim{keepdim}"),
            Operand::wide("input", &[2, 1, 2, 1, 2, 1, 2, 1, 2], ramp(32)),
            VarOptions::new([0, 4, -1], keepdim, 0),
            vec![-0.5, 1.5, 0.0, -1.0],
        ));
    }

    rows.extend(row(
        family,
        "n10_large_empty",
        Operand::wide("input", &[1 << 30, 1 << 30, 0], vec![]),
        VarOptions::new([0, 1], false, 0),
        vec![],
    ));

    rows
}
