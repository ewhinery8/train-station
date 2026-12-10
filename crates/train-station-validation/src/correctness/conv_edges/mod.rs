//! `conv1d` and `conv2d` public-option, no-bias, IEEE, requested-demand and
//! refusal scenarios, added beside the shared convolution population of `conv.rs` (which keeps the
//! grouped, depthwise, stride, dilation, same, valid, empty, layout and packed rows).
use train_station::ErrorKind;

use crate::contract::ConvWords;
use crate::correctness::conv::Row;

mod complex_cases;
mod complex_execute;
mod complex_oracle;
mod dtypes;
#[cfg(test)]
mod tests;
pub(in crate::correctness) use complex_cases::{
    convolution as complex_cases, rms_cases as complex_rms_cases,
    rms_ledger_rows as complex_rms_ledger_rows,
};
pub(in crate::correctness) use complex_execute::execute as execute_complex;
mod two_dimensional;
mod typed_execute;
mod typed_oracle;
pub(in crate::correctness) use typed_oracle::{
    native_expected_normalization, native_layout_divergence,
};

pub(in crate::correctness) use dtypes::{cases as dtype_cases, checks, dtype};
pub(in crate::correctness) use typed_execute::execute as execute_typed;

pub(super) use two_dimensional::rows_2d;

const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

/// `(stride, padding, dilation, groups, mode)` of one axis; mode 0 zeros, 1 same, 2 valid.
fn words((stride, padding, dilation): (u64, u64, u64), groups: u64, mode: u64) -> ConvWords {
    ConvWords([stride, 1, padding, 0, dilation, 1, groups, mode])
}

fn seq(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 11 % 29) as f32 - 14.0) / 16.0)
        .collect()
}

/// The grouped base scenario: input `[1, 4, 7]`, weight `[6, 2, 3]`, two groups, padding one.
fn base(name: &'static str) -> Row {
    Row {
        words: words((1, 1, 1), 2, 0),
        ..Row::new(name, vec![1, 4, 7], vec![6, 2, 3])
    }
}

fn shaped(name: &'static str, shapes: (&[usize], &[usize]), words: ConvWords) -> Row {
    Row {
        words,
        ..Row::new(name, shapes.0.to_vec(), shapes.1.to_vec())
    }
}

fn without_bias(name: &'static str, tracking: u8) -> Row {
    Row {
        has_bias: false,
        tracking,
        ..base(name)
    }
}

fn tracked(name: &'static str, tracking: u8) -> Row {
    Row {
        tracking,
        ..base(name)
    }
}

/// A scenario over one input channel with explicit values of the input, weight and bias.
fn explicit(name: &'static str, operands: ([f32; 7], Vec<f32>, Vec<f32>)) -> Row {
    let (input, weight, bias) = operands;
    let outputs = bias.len();
    let kernel = weight.len() / outputs;
    Row {
        data: Some([input.to_vec(), weight, bias]),
        words: words((1, 1, 1), 1, 0),
        ..Row::new(name, vec![1, 1, 7], vec![outputs, 1, kernel])
    }
}

fn refused(mut row: Row) -> Row {
    row.tracking = 0;
    row.error = true;
    row.refusal = Some(ErrorKind::Shape);
    row
}

pub(super) fn rows_1d() -> Vec<Row> {
    let mut rows = vec![
        without_bias("no_bias", 3),
        without_bias("no_bias_input_only", 1),
        without_bias("no_bias_weight_only", 2),
        tracked("demand_input_weight", 3),
        tracked("demand_input_bias", 5),
        tracked("demand_weight_bias", 6),
        shaped(
            "stride_dilation_padding",
            (&[2, 4, 13], &[6, 2, 3]),
            words((2, 3, 2), 2, 0),
        ),
        shaped(
            "unbatched_padded",
            (&[4, 9], &[6, 2, 3]),
            words((2, 1, 1), 2, 0),
        ),
        shaped(
            "padding_exceeds_kernel",
            (&[1, 4, 3], &[6, 2, 1]),
            words((1, 5, 1), 2, 0),
        ),
        shaped(
            "stride_beyond_input",
            (&[1, 4, 7], &[6, 2, 3]),
            words((11, 0, 1), 2, 0),
        ),
        shaped(
            "kernel_equals_input",
            (&[1, 4, 7], &[6, 2, 7]),
            words((1, 0, 1), 2, 2),
        ),
        shaped(
            "single_position",
            (&[1, 2, 1], &[3, 2, 1]),
            words((1, 0, 1), 1, 0),
        ),
        shaped(
            "dilated_same",
            (&[1, 4, 9], &[6, 2, 3]),
            words((1, 0, 3), 2, 1),
        ),
        Row {
            has_bias: false,
            tracking: 3,
            ..shaped(
                "empty_batch_no_bias",
                (&[0, 4, 7], &[6, 2, 3]),
                words((1, 1, 1), 2, 0),
            )
        },
        Row {
            has_bias: false,
            tracking: 3,
            ..shaped(
                "zero_channels_no_bias",
                (&[1, 0, 7], &[6, 0, 3]),
                words((1, 1, 1), 2, 0),
            )
        },
    ];

    // IEEE values through the chain, the padded zero and the bias add.
    let specials = [
        INF,
        -INF,
        NAN,
        -0.0,
        0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
    ];
    rows.push(explicit(
        "nonfinite_input",
        (
            specials,
            vec![0.5, -1.0, 2.0, 1.0, 0.0, -0.5],
            vec![0.25, -0.5],
        ),
    ));
    rows.push(explicit(
        "nonfinite_weight_padded",
        (
            [1.0, 2.0, -1.0, 0.5, 0.0, 3.0, -2.0],
            vec![INF, 1.0, 0.0, NAN, -INF, 2.0],
            vec![0.0, 0.0],
        ),
    ));
    rows.push(explicit(
        "nonfinite_bias",
        (
            [1.0, 2.0, -1.0, 0.5, 0.0, 3.0, -2.0],
            vec![1.0, 0.5, -1.0, 0.0, 1.0, 2.0, -1.0, 1.0, 0.0],
            vec![NAN, INF, -INF],
        ),
    ));
    // +inf and -inf meet in the chain and in the bias add.
    rows.push(explicit(
        "opposite_infinities",
        (
            [INF, INF, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![1.0, -1.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, -INF],
        ),
    ));
    rows.push(explicit(
        "signed_zero",
        (
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0],
            vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            vec![-0.0, 0.0],
        ),
    ));

    let mut grouped = base("nonfinite_grouped_strided");
    grouped.words = words((2, 1, 1), 2, 0);
    let mut input = seq(28);
    for position in [3, 9, 15, 22] {
        input[position] = specials[position % 7];
    }
    let mut weight = seq(36);
    weight[5] = INF;
    weight[20] = NAN;
    grouped.data = Some([input, weight, seq(6)]);
    rows.push(grouped);

    // Signed and nonfinite cotangents over the finite grouped base (7 positions, 6 channels).
    let mut signed = base("grad_signed_seed");
    signed.seed = Some(
        (0..42)
            .map(|index| {
                if index == 7 {
                    -0.0
                } else {
                    (index as f32 - 20.5) * 0.03
                }
            })
            .collect(),
    );
    rows.push(signed);

    let mut nonfinite = base("grad_nonfinite_seed");
    let mut seed = seq(42);
    seed[..5].copy_from_slice(&[NAN, INF, -INF, -0.0, 0.0]);
    nonfinite.seed = Some(seed);
    rows.push(nonfinite);

    // Refusals by kind: ranks, channels, groups, extents, bias and overflow.
    let defaults = words((1, 1, 1), 2, 0);
    let mut refusals = vec![
        shaped("bad_input_rank", (&[7], &[6, 2, 3]), defaults),
        shaped("bad_input_rank_four", (&[1, 1, 4, 7], &[6, 2, 3]), defaults),
        shaped("bad_weight_rank", (&[1, 4, 7], &[6, 2]), defaults),
        shaped("channel_mismatch", (&[1, 4, 7], &[6, 3, 3]), defaults),
        shaped(
            "groups_not_dividing_outputs",
            (&[1, 4, 7], &[6, 1, 3]),
            words((1, 1, 1), 4, 0),
        ),
        shaped(
            "kernel_exceeds_input",
            (&[1, 4, 7], &[6, 2, 9]),
            words((1, 0, 1), 2, 2),
        ),
        shaped(
            "dilated_kernel_exceeds_input",
            (&[1, 4, 7], &[6, 2, 3]),
            words((1, 0, 4), 2, 2),
        ),
        // A zero-size kernel is refused by the candidate (core test); the pinned LibTorch raises
        // an exception the native recipe does not classify, so no scenario reaches it.
        shaped("zero_length", (&[1, 4, 0], &[6, 2, 3]), defaults),
        shaped("zero_output_channels", (&[1, 4, 7], &[0, 2, 3]), defaults),
    ];

    for (name, bias) in [
        ("bias_length", vec![7]),
        ("bias_scalar", vec![]),
        ("bias_matrix", vec![1, 6]),
    ] {
        let mut row = base(name);
        row.bias_shape = Some(bias);
        refusals.push(row);
    }

    let mut dilation = base("overflowing_dilation");
    dilation.words.0[4] = u64::MAX;
    refusals.push(dilation);

    let mut padding = base("overflowing_padding");
    padding.words.0[2] = u64::MAX;
    refusals.push(padding);

    rows.extend(refusals.into_iter().map(refused));

    rows
}
