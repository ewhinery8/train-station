//! Half row fixtures prove exact F32 normalization sums and retain published half outputs.

use super::{Scenario, decode, encode};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::oracle::typed_softmax;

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

fn row(family: &str, name: &str, input: Operand, (axis, brain): (i64, bool)) -> Scenario {
    let fixture = fixture(&[input]).expect("typed softmax fixture");
    let (output, gradients, seed) =
        typed_softmax::expected(&fixture, (axis, family == "log_softmax"), brain);

    Scenario {
        name: format!(
            "half_{}_{family}_{name}",
            if brain { "bf16" } else { "f16" }
        ),
        fixture,
        output,
        gradients,
        seed,
        attributes: axis.to_le_bytes().to_vec(),
        brain,
    }
}

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();

    for count in [
        0, 1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 16385,
    ] {
        rows.push(row(
            family,
            &format!("width_{count}"),
            operand(&vec![0.0; count], &[count], brain),
            (-1, brain),
        ));
    }

    for (name, values) in [
        ("signed_zero", vec![-0.0, 0.0]),
        ("negative_infinity", vec![f32::NEG_INFINITY; 3]),
        ("positive_infinity", vec![0.0, f32::INFINITY]),
        ("nan", vec![0.0, f32::NAN]),
        ("large_offset", vec![32768.0; 3]),
        ("negative_huge", vec![-32768.0; 3]),
        ("singleton_subnormal", vec![decode(1, brain) as f32]),
        ("masked", vec![f32::NEG_INFINITY, 0.0, 0.0]),
        ("masked_blocks", {
            let mut values = vec![f32::NEG_INFINITY; 3072];
            values[1030] = 0.0;
            values[2500] = 0.0;
            values
        }),
    ] {
        rows.push(row(
            family,
            name,
            operand(&values, &[values.len()], brain),
            (0, brain),
        ));
    }

    rows.push(row(
        family,
        "rows",
        operand(&[0.0; 99], &[3, 33], brain),
        (1, brain),
    ));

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
        rows.push(row(family, name, input, (1, brain)));
    }

    // The view keeps logical [3, 33]. Retain its non-last-axis reduction separately from
    // the intended 33-wide rows: constant column seeds expose native FMA cancellation.
    rows.push(row(
        family,
        "transposed_axis0",
        operand(&[0.0; 99], &[3, 33], brain).transposed(),
        (0, brain),
    ));
    rows.push(row(
        family,
        "empty_rows",
        operand(&[], &[2, 0], brain),
        (1, brain),
    ));
    rows.push(row(
        family,
        "zero_rows",
        operand(&[], &[0, 3], brain),
        (1, brain),
    ));
    rows.push(row(
        family,
        "scalar",
        operand(&[-2.0], &[], brain),
        (0, brain),
    ));
    rows.push(row(
        family,
        "n10_heap_rank",
        operand(&[0.0; 32], &[2, 1, 2, 1, 2, 1, 2, 1, 2], brain),
        (-1, brain),
    ));
    rows.push(row(
        family,
        "n10_large_empty",
        operand(&[], &[1 << 30, 1 << 30, 0], brain),
        (-1, brain),
    ));

    rows
}
