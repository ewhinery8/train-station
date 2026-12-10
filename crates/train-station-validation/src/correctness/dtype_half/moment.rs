//! Half moments use exact dyadic fixtures and F32 arithmetic before a single half store.

use train_station::VarOptions;

use super::{Scenario, encode};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::oracle::typed_moment;

fn operand(values: &[f32], shape: &[usize], brain: bool) -> Operand {
    let words: Vec<_> = values
        .iter()
        .map(|&value| encode(f64::from(value), brain))
        .collect();
    Operand::half_bits(
        "input",
        shape,
        (
            if brain { "bf16" } else { "f16" },
            &words,
            values.iter().map(|&value| f64::from(value)).collect(),
        ),
    )
    .tracked()
}

fn row(family: &str, brain: bool, name: &str, input: Operand, options: VarOptions) -> Scenario {
    let fixture = fixture(&[input]).expect("typed moment fixture");
    let (output, gradients, seed) = typed_moment::expected(family, &fixture, &options, brain);

    Scenario {
        name: format!("half_{}_moment_{name}", if brain { "bf16" } else { "f16" }),
        fixture,
        output,
        gradients,
        seed,
        attributes: options.encode(),
        brain,
    }
}

fn balanced(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            if count % 2 == 1 && index + 1 == count {
                0.0
            } else if index % 2 == 0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();
    // Count minus correction is a power of two: the native half VJP's primitive
    // boundaries and the required single-store derivative agree exactly on these fixtures.
    for count in [0, 1, 2, 33, 65, 1025, 16385] {
        rows.push(row(
            family,
            brain,
            &format!("width_{count}"),
            operand(&balanced(count), &[count], brain),
            VarOptions::new([], false, usize::from(count > 2)),
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0, -0.0, 0.0]),
        ("constant", vec![2.0; 4]),
        ("nan", vec![1.0, f32::NAN, -1.0, 0.0]),
        ("infinity", vec![1.0, f32::INFINITY, -1.0, 0.0]),
        ("variance_overflow", vec![-512.0, 512.0]),
    ] {
        rows.push(row(
            family,
            brain,
            name,
            operand(&values, &[values.len()], brain),
            VarOptions::new([], false, 0),
        ));
    }

    for correction in [1, 2, 3] {
        for whole in [false, true] {
            rows.push(row(
                family,
                brain,
                &format!("dof_c{correction}_whole{whole}"),
                operand(&[-1.0, 1.0], &[2], brain),
                VarOptions::new(if whole { vec![] } else { vec![0] }, false, correction),
            ));
        }
    }

    let values: Vec<_> = (0..3)
        .flat_map(|row| {
            balanced(33)
                .into_iter()
                .map(move |value| value + row as f32 * 2.0)
        })
        .collect();

    for keepdim in [false, true] {
        rows.push(row(
            family,
            brain,
            &format!("rows_keepdim{keepdim}"),
            operand(&values, &[3, 33], brain),
            VarOptions::new([-1], keepdim, 1),
        ));
    }

    rows.push(row(
        family,
        brain,
        "transposed",
        operand(&values, &[3, 33], brain).transposed(),
        VarOptions::new([1], false, 1),
    ));
    rows.push(row(
        family,
        brain,
        "offset",
        operand(&balanced(33), &[33], brain).offset(3),
        VarOptions::new([0], false, 1),
    ));
    rows.push(row(
        family,
        brain,
        "expanded",
        operand(&balanced(33), &[1, 33], brain).expanded(&[3, 33]),
        VarOptions::new([1], false, 1),
    ));
    rows.push(row(
        family,
        brain,
        "empty_rows",
        operand(&[], &[2, 0], brain),
        VarOptions::new([1], false, 1),
    ));
    rows.push(row(
        family,
        brain,
        "zero_output",
        operand(&[], &[0, 3], brain),
        VarOptions::new([1], false, 1),
    ));
    rows.push(row(
        family,
        brain,
        "scalar",
        operand(&[2.0], &[], brain),
        VarOptions::new([], false, 0),
    ));

    for keepdim in [false, true] {
        rows.push(row(
            family,
            brain,
            &format!("n10_heap_rank_keepdim{keepdim}"),
            operand(&balanced(32), &[2, 1, 2, 1, 2, 1, 2, 1, 2], brain),
            VarOptions::new([0, 4, -1], keepdim, 0),
        ));
    }

    rows.push(row(
        family,
        brain,
        "n10_large_empty",
        operand(&[], &[1 << 30, 1 << 30, 0], brain),
        VarOptions::new([0, 1], false, 0),
    ));

    rows
}
