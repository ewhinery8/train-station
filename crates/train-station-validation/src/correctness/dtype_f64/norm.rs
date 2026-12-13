//! F64 norm axes, orders, range boundaries and nonuniform seeded derivatives.

use train_station::NormOptions;

use super::{Operand, Scenario};
use crate::correctness::{CheckKind, EquivalenceKind, ObligationKind};

fn options(order: f32, dims: &[isize], keepdim: bool) -> NormOptions {
    NormOptions::new(
        order,
        (!dims.is_empty()).then(|| dims.to_vec().into_boxed_slice()),
        keepdim,
    )
}

#[allow(clippy::too_many_arguments)]
fn row(
    family: &str,
    name: &str,
    input: Operand,
    options: NormOptions,
    seed: Vec<f64>,
) -> Vec<Scenario> {
    let attributes = options.encode();
    let mut gradient = Scenario::vjp(family, name, vec![input.clone().tracked()])
        .with_attributes(attributes.clone())
        .seeded(seed);
    if options.p() == 0.0 {
        // DIV norm-p0-defined-zero: ATen returns an undefined derivative; this
        // workspace retains its existing defined dense-zero gradient contract.
        gradient.kind = ObligationKind::WorkspaceDivergence;
        gradient.equivalence = EquivalenceKind::WorkspaceDivergence;
        gradient.checks = &[CheckKind::GradientOracle, CheckKind::CanonicalInvariance];
    }

    vec![
        Scenario::forward(name, vec![input]).with_attributes(attributes),
        gradient,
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
            &if count == 33 {
                "full_reduce".to_string()
            } else {
                format!("width_{count}")
            },
            Operand::wide("input", &[count], ramp(count)),
            options(2.0, &[], false),
            vec![-0.5],
        ));
    }

    for (name, values) in [
        ("zero_vector", vec![-0.0, 0.0, -0.0, 0.0]),
        ("nan", vec![1.0, f64::NAN, -1.0, 0.0]),
        ("infinity", vec![1.0, f64::INFINITY, -1.0, 0.0]),
        ("tiny", vec![-1.0e-150, 1.0e-150, -2.0e-150, 2.0e-150]),
        ("square_overflow", vec![1.0e200, -1.0e200]),
        (
            "wide_precision",
            vec![1.0 + 2.0f64.powi(-35), 1.0 - 2.0f64.powi(-35), 1.0, 1.0],
        ),
    ] {
        rows.extend(row(
            family,
            name,
            Operand::wide("input", &[values.len()], values),
            options(2.0, &[], false),
            vec![-0.5],
        ));
    }

    for order in [
        0.0,
        1.0,
        0.5,
        1.5,
        3.0,
        -1.0,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let name = if order == 0.0 {
            "dense_zero_p0".to_string()
        } else {
            format!("order_{:08x}", order.to_bits())
        };

        rows.extend(row(
            family,
            &name,
            Operand::wide(
                "input",
                &[2, 4],
                vec![-1.0, 2.0, -2.0, 0.5, 1.0, -1.0, 1.0, 1.0],
            ),
            options(order, &[1], false),
            vec![-0.5, 1.5],
        ));
    }

    for order in [
        1.0,
        0.5,
        1.5,
        3.0,
        -1.0,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        rows.extend(row(
            family,
            &format!("zero_order_{:08x}", order.to_bits()),
            Operand::wide("input", &[4], vec![-0.0, 0.0, 0.0, -0.0]),
            options(order, &[], false),
            vec![1.5],
        ));
    }

    rows.extend(view_rows(family));
    rows
}

fn view_rows(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for keepdim in [false, true] {
        rows.extend(row(
            family,
            &format!("rows_keepdim{keepdim}"),
            Operand::wide("input", &[3, 33], ramp(99)),
            options(2.0, &[-1], keepdim),
            vec![-0.5, 1.5, 0.0],
        ));
    }

    rows.extend(row(
        family,
        "transposed",
        Operand::wide("input", &[3, 33], ramp(99)).transposed(),
        options(2.0, &[1], false),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "offset",
        Operand::wide("input", &[33], ramp(33)).offset(3),
        options(2.0, &[0], false),
        vec![1.5],
    ));
    rows.extend(row(
        family,
        "expanded",
        Operand::wide("input", &[1, 33], ramp(33)).expanded(&[3, 33]),
        options(2.0, &[1], false),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "multiple_axes",
        Operand::wide("input", &[2, 3, 4], ramp(24)),
        options(2.0, &[0, -1], true),
        vec![-0.5, 1.5, 0.0],
    ));
    rows.extend(row(
        family,
        "empty_rows",
        Operand::wide("input", &[2, 0], vec![]),
        options(2.0, &[1], false),
        vec![-0.5, 1.5],
    ));
    rows.extend(row(
        family,
        "zero_output",
        Operand::wide("input", &[0, 3], vec![]),
        options(2.0, &[1], false),
        vec![],
    ));
    rows.extend(row(
        family,
        "scalar",
        Operand::wide("input", &[], vec![-2.0]),
        options(2.0, &[], false),
        vec![-0.5],
    ));

    for keepdim in [false, true] {
        rows.extend(row(
            family,
            &format!("n10_heap_rank_keepdim{keepdim}"),
            Operand::wide("input", &[2, 1, 2, 1, 2, 1, 2, 1, 2], ramp(32)),
            options(2.0, &[0, 4, -1], keepdim),
            vec![-0.5, 1.5, 0.0, -1.0],
        ));
    }

    rows.extend(row(
        family,
        "n10_large_empty",
        Operand::wide("input", &[1 << 30, 1 << 30, 0], vec![]),
        options(2.0, &[0, 1], false),
        vec![],
    ));

    rows
}
