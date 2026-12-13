//! Half norm cases keep power sums exact and exercise the single half publication.

use train_station::NormOptions;

use super::{Scenario, decode, encode};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::oracle::typed_norm;

fn operand(values: &[f32], shape: &[usize], brain: bool) -> Operand {
    let words: Vec<_> = values
        .iter()
        .map(|&value| encode(f64::from(value), brain))
        .collect();
    let decoded = words.iter().map(|&word| decode(word, brain)).collect();
    Operand::half_bits(
        "input",
        shape,
        (if brain { "bf16" } else { "f16" }, &words, decoded),
    )
    .tracked()
}

fn options(order: f32, dims: &[isize], keepdim: bool) -> NormOptions {
    NormOptions::new(
        order,
        (!dims.is_empty()).then(|| dims.to_vec().into_boxed_slice()),
        keepdim,
    )
}

fn row(brain: bool, name: &str, input: Operand, options: NormOptions) -> Scenario {
    let fixture = fixture(&[input]).expect("typed norm fixture");
    let (output, gradients, seed) = typed_norm::expected(&fixture, &options, brain);

    Scenario {
        name: format!("half_{}_norm_{name}", if brain { "bf16" } else { "f16" }),
        fixture,
        output,
        gradients,
        seed,
        attributes: options.encode(),
        brain,
    }
}

fn sparse(count: usize) -> Vec<f32> {
    let mut values = vec![0.0; count];
    for (index, value) in values.iter_mut().take(4).enumerate() {
        *value = if index % 2 == 0 { -1.0 } else { 1.0 };
    }
    values
}

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for count in [0, 1, 4, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 16385] {
        rows.push(row(
            brain,
            &format!("width_{count}"),
            operand(&sparse(count), &[count], brain),
            options(2.0, &[], false),
        ));
    }

    for (name, values) in [
        ("zero_vector", vec![-0.0, 0.0, -0.0, 0.0]),
        ("nan", vec![1.0, f32::NAN, -1.0, 0.0]),
        ("infinity", vec![1.0, f32::INFINITY, -1.0, 0.0]),
        ("square_overflow", vec![-512.0, 512.0, -512.0, 512.0]),
    ] {
        rows.push(row(
            brain,
            name,
            operand(&values, &[values.len()], brain),
            options(2.0, &[], false),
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
        let count = if matches!(order, 1.5 | 3.0) { 8 } else { 4 };
        let name = if order == 0.0 {
            "dense_zero_p0".to_string()
        } else {
            format!("order_{:08x}", order.to_bits())
        };
        let values: Vec<_> = (0..count * 3)
            .map(|index| if index % 2 == 0 { -1.0 } else { 1.0 })
            .collect();

        rows.push(row(
            brain,
            &name,
            operand(&values, &[3, count], brain),
            options(order, &[1], false),
        ));
    }

    rows.extend(view_rows(brain));
    rows
}

fn view_rows(brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let values: Vec<_> = (0..3).flat_map(|_| sparse(33)).collect();
    for keepdim in [false, true] {
        rows.push(row(
            brain,
            &format!("rows_keepdim{keepdim}"),
            operand(&values, &[3, 33], brain),
            options(2.0, &[-1], keepdim),
        ));
    }

    rows.push(row(
        brain,
        "transposed",
        operand(&values, &[3, 33], brain).transposed(),
        options(2.0, &[1], false),
    ));
    rows.push(row(
        brain,
        "offset",
        operand(&sparse(33), &[33], brain).offset(3),
        options(2.0, &[0], false),
    ));
    rows.push(row(
        brain,
        "expanded",
        operand(&sparse(33), &[1, 33], brain).expanded(&[3, 33]),
        options(2.0, &[1], false),
    ));
    rows.push(row(
        brain,
        "multiple_axes",
        operand(&[1.0; 24], &[2, 3, 4], brain),
        options(1.0, &[0, -1], true),
    ));
    rows.push(row(
        brain,
        "empty_rows",
        operand(&[], &[2, 0], brain),
        options(2.0, &[1], false),
    ));
    rows.push(row(
        brain,
        "zero_output",
        operand(&[], &[0, 3], brain),
        options(2.0, &[1], false),
    ));
    rows.push(row(
        brain,
        "scalar",
        operand(&[-2.0], &[], brain),
        options(2.0, &[], false),
    ));
    rows.push(row(
        brain,
        "singleton_subnormal",
        operand(&[decode(1, brain) as f32], &[1], brain),
        options(2.0, &[], false),
    ));

    for keepdim in [false, true] {
        rows.push(row(
            brain,
            &format!("n10_heap_rank_keepdim{keepdim}"),
            operand(&[1.0; 32], &[2, 1, 2, 1, 2, 1, 2, 1, 2], brain),
            options(1.0, &[0, 4, -1], keepdim),
        ));
    }

    rows.push(row(
        brain,
        "n10_large_empty",
        operand(&[], &[1 << 30, 1 << 30, 0], brain),
        options(2.0, &[0, 1], false),
    ));

    rows
}

pub(super) fn is_zero_divergence(scenario: &Scenario, order: u32) -> bool {
    order == 1 && scenario.name.ends_with("dense_zero_p0")
}

pub(super) fn checks(scenario: &Scenario, order: u32) -> &'static [super::CheckKind] {
    if is_zero_divergence(scenario, order) {
        // DIV norm-p0-defined-zero preserves the dense zero when ATen's derivative is undefined.
        &[
            super::CheckKind::GradientState,
            super::CheckKind::GradientOracle,
            super::CheckKind::CanonicalInvariance,
        ]
    } else {
        super::checks("norm", order)
    }
}
