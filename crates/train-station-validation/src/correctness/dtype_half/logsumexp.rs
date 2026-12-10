//! Half logsumexp fixtures isolate F32 accumulation and final half publication.

use train_station::ReduceOptions;

use super::{Scenario, decode, encode};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::oracle::typed_logsumexp;

fn operand(values: &[f32], shape: &[usize], brain: bool) -> Operand {
    let words: Vec<_> = values
        .iter()
        .map(|&value| encode(f64::from(value), brain))
        .collect();
    let values = words.iter().map(|&word| decode(word, brain)).collect();
    Operand::half_bits(
        "input",
        shape,
        (if brain { "bf16" } else { "f16" }, &words, values),
    )
    .tracked()
}

fn row(brain: bool, name: &str, input: Operand, options: ReduceOptions) -> Scenario {
    let fixture = fixture(&[input]).expect("typed logsumexp fixture");
    let (output, gradients, seed) = typed_logsumexp::expected(&fixture, &options, brain);

    Scenario {
        name: format!(
            "half_{}_logsumexp_{name}",
            if brain { "bf16" } else { "f16" }
        ),
        fixture,
        output,
        gradients,
        seed,
        attributes: options.encode(),
        brain,
    }
}

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for count in [0, 1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1025, 16385] {
        rows.push(row(
            brain,
            &format!("width_{count}"),
            operand(&vec![0.0; count], &[count], brain),
            ReduceOptions::new([], false),
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0]),
        ("negative_infinity", vec![f32::NEG_INFINITY; 3]),
        ("positive_infinity", vec![0.0, f32::INFINITY]),
        ("nan", vec![0.0, f32::NAN]),
        ("large_offset", vec![32768.0; 2]),
        ("negative_huge", vec![-32768.0; 2]),
        ("singleton_subnormal", vec![decode(1, brain) as f32]),
        ("masked_blocks", {
            let mut values = vec![f32::NEG_INFINITY; 3072];
            values[1030] = 0.0;
            values[2500] = 0.0;
            values
        }),
    ] {
        rows.push(row(
            brain,
            name,
            operand(&values, &[values.len()], brain),
            ReduceOptions::new([0], false),
        ));
    }

    for keepdim in [false, true] {
        rows.push(row(
            brain,
            &format!("rows_keepdim{keepdim}"),
            operand(&[0.0; 99], &[3, 33], brain),
            ReduceOptions::new([-1], keepdim),
        ));
        rows.push(row(
            brain,
            &format!("multiple_axes_keepdim{keepdim}"),
            operand(&[0.0; 24], &[2, 3, 4], brain),
            ReduceOptions::new([0, -1], keepdim),
        ));
    }

    for (name, input) in [
        ("offset", operand(&[0.0; 99], &[3, 33], brain).offset(3)),
        (
            "transposed",
            operand(&[0.0; 99], &[3, 33], brain).transposed(),
        ),
        (
            "expanded",
            operand(&[0.0; 33], &[1, 33], brain).expanded(&[3, 33]),
        ),
    ] {
        rows.push(row(
            brain,
            name,
            input,
            ReduceOptions::new([if name == "transposed" { 0 } else { 1 }], false),
        ));
    }

    rows.push(row(
        brain,
        "empty_rows",
        operand(&[], &[2, 0], brain),
        ReduceOptions::new([1], false),
    ));
    rows.push(row(
        brain,
        "zero_output",
        operand(&[], &[0, 3], brain),
        ReduceOptions::new([1], false),
    ));
    rows.push(row(
        brain,
        "scalar",
        operand(&[-2.0], &[], brain),
        ReduceOptions::new([], false),
    ));

    for keepdim in [false, true] {
        rows.push(row(
            brain,
            &format!("n10_heap_rank_keepdim{keepdim}"),
            operand(&[0.0; 32], &[2, 1, 2, 1, 2, 1, 2, 1, 2], brain),
            ReduceOptions::new([0, 4, -1], keepdim),
        ));
    }

    rows.push(row(
        brain,
        "n10_large_empty",
        operand(&[], &[1 << 30, 1 << 30, 0], brain),
        ReduceOptions::new([0, 1], false),
    ));

    rows
}
