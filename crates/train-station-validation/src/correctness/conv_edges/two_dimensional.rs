//! `conv2d` public-option, no-bias, IEEE, requested-demand and refusal scenarios.
use crate::contract::ConvWords;
use crate::correctness::conv::Row;
use crate::correctness::conv_edges::{INF, NAN, refused, seq};

/// `(stride, padding, dilation)` per axis, as eight words.
fn words2(
    (stride, padding, dilation): ([u64; 2], [u64; 2], [u64; 2]),
    groups: u64,
    mode: u64,
) -> ConvWords {
    ConvWords([
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        dilation[0],
        dilation[1],
        groups,
        mode,
    ])
}

/// Unit stride and dilation with the same padding on both axes.
const fn pad2(padding: u64) -> ([u64; 2], [u64; 2], [u64; 2]) {
    ([1, 1], [padding, padding], [1, 1])
}

/// The grouped base scenario: input `[1, 4, 5, 7]`, weight `[6, 2, 2, 3]`, two groups, padding one.
fn base2(name: &'static str) -> Row {
    Row {
        words: words2(pad2(1), 2, 0),
        ..Row::new(name, vec![1, 4, 5, 7], vec![6, 2, 2, 3])
    }
}

fn shaped2(name: &'static str, shapes: (&[usize], &[usize]), words: ConvWords) -> Row {
    Row {
        words,
        ..Row::new(name, shapes.0.to_vec(), shapes.1.to_vec())
    }
}

/// A scenario over one input channel and a single row padded once on each side, with explicit
/// values of the input, the first kernel row per output channel (the second is its reverse) and
/// the bias. The row of zero padding meets every tap of the second kernel row.
fn explicit2(name: &'static str, operands: ([f32; 7], Vec<f32>, Vec<f32>)) -> Row {
    let (input, taps, bias) = operands;
    let outputs = bias.len();
    let width = taps.len() / outputs;

    let weight: Vec<f32> = taps
        .chunks(width)
        .flat_map(|row| row.iter().copied().chain(row.iter().rev().copied()))
        .collect();

    Row {
        data: Some([input.to_vec(), weight, bias]),
        words: words2(pad2(1), 1, 0),
        ..Row::new(name, vec![1, 1, 1, 7], vec![outputs, 1, 2, width])
    }
}

pub(in crate::correctness) fn rows_2d() -> Vec<Row> {
    let without_bias = |name, tracking| Row {
        has_bias: false,
        tracking,
        ..base2(name)
    };
    let tracked = |name, tracking| Row {
        tracking,
        ..base2(name)
    };

    let mut rows = vec![
        without_bias("no_bias", 3),
        without_bias("no_bias_input_only", 1),
        without_bias("no_bias_weight_only", 2),
        tracked("demand_input_weight", 3),
        tracked("demand_input_bias", 5),
        tracked("demand_weight_bias", 6),
        shaped2(
            "stride_dilation_padding",
            (&[2, 4, 9, 13], &[6, 2, 2, 3]),
            words2(([2, 1], [2, 3], [2, 2]), 2, 0),
        ),
        shaped2(
            "unbatched_padded",
            (&[4, 5, 9], &[6, 2, 2, 3]),
            words2(([2, 1], [1, 1], [1, 1]), 2, 0),
        ),
        shaped2(
            "padding_exceeds_kernel",
            (&[1, 4, 2, 3], &[6, 2, 1, 1]),
            words2(([1, 1], [5, 4], [1, 1]), 2, 0),
        ),
        shaped2(
            "stride_beyond_input",
            (&[1, 4, 5, 7], &[6, 2, 2, 3]),
            words2(([11, 11], [0, 0], [1, 1]), 2, 0),
        ),
        shaped2(
            "kernel_equals_input",
            (&[1, 4, 5, 7], &[6, 2, 5, 7]),
            words2(pad2(0), 2, 2),
        ),
        shaped2(
            "single_position",
            (&[1, 2, 1, 1], &[3, 2, 1, 1]),
            words2(pad2(0), 1, 0),
        ),
        shaped2(
            "dilated_same",
            (&[1, 4, 5, 9], &[6, 2, 3, 3]),
            words2(([1, 1], [0, 0], [3, 3]), 2, 1),
        ),
        Row {
            has_bias: false,
            tracking: 3,
            ..shaped2(
                "empty_batch_no_bias",
                (&[0, 4, 5, 7], &[6, 2, 2, 3]),
                words2(pad2(1), 2, 0),
            )
        },
        Row {
            has_bias: false,
            tracking: 3,
            ..shaped2(
                "zero_channels_no_bias",
                (&[1, 0, 5, 7], &[6, 0, 2, 3]),
                words2(pad2(1), 2, 0),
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
    rows.push(explicit2(
        "nonfinite_input",
        (
            specials,
            vec![0.5, -1.0, 2.0, 1.0, 0.0, -0.5],
            vec![0.25, -0.5],
        ),
    ));
    rows.push(explicit2(
        "nonfinite_weight_padded",
        (
            [1.0, 2.0, -1.0, 0.5, 0.0, 3.0, -2.0],
            vec![INF, 1.0, 0.0, NAN, -INF, 2.0],
            vec![0.0, 0.0],
        ),
    ));
    rows.push(explicit2(
        "nonfinite_bias",
        (
            [1.0, 2.0, -1.0, 0.5, 0.0, 3.0, -2.0],
            vec![1.0, 0.5, -1.0, 0.0, 1.0, 2.0, -1.0, 1.0, 0.0],
            vec![NAN, INF, -INF],
        ),
    ));
    // +inf and -inf meet in the chain and in the bias add.
    rows.push(explicit2(
        "opposite_infinities",
        (
            [INF, INF, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![1.0, -1.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, -INF],
        ),
    ));
    rows.push(explicit2(
        "signed_zero",
        (
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0],
            vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            vec![-0.0, 0.0],
        ),
    ));

    let mut grouped = base2("nonfinite_grouped_strided");
    grouped.words = words2(([2, 2], [1, 1], [1, 1]), 2, 0);
    let mut input = seq(140);
    for position in [3, 9, 15, 22, 61, 97] {
        input[position] = specials[position % 7];
    }
    let mut weight = seq(72);
    weight[5] = INF;
    weight[20] = NAN;
    weight[41] = -INF;
    grouped.data = Some([input, weight, seq(6)]);
    rows.push(grouped);

    // Signed and nonfinite cotangents over the finite grouped base (6 x 7 positions, 6 channels).
    let mut signed = base2("grad_signed_seed");
    signed.seed = Some(
        (0..252)
            .map(|index| {
                if index == 7 {
                    -0.0
                } else {
                    (index as f32 - 100.5) * 0.03
                }
            })
            .collect(),
    );
    rows.push(signed);

    let mut nonfinite = base2("grad_nonfinite_seed");
    let mut seed = seq(252);
    seed[..5].copy_from_slice(&[NAN, INF, -INF, -0.0, 0.0]);
    nonfinite.seed = Some(seed);
    rows.push(nonfinite);

    // Refusals by kind: ranks, channels, groups, extents on either axis, bias and overflow.
    let defaults = words2(pad2(1), 2, 0);
    let valid = words2(pad2(0), 2, 2);
    let mut refusals = vec![
        shaped2("bad_input_rank", (&[7], &[6, 2, 2, 3]), defaults),
        shaped2(
            "bad_input_rank_five",
            (&[1, 1, 4, 5, 7], &[6, 2, 2, 3]),
            defaults,
        ),
        shaped2("bad_weight_rank", (&[1, 4, 5, 7], &[6, 2, 3]), defaults),
        shaped2("channel_mismatch", (&[1, 4, 5, 7], &[6, 3, 2, 3]), defaults),
        shaped2(
            "groups_not_dividing_outputs",
            (&[1, 4, 5, 7], &[6, 1, 2, 3]),
            words2(pad2(1), 4, 0),
        ),
        shaped2(
            "kernel_exceeds_input",
            (&[1, 4, 5, 7], &[6, 2, 2, 9]),
            valid,
        ),
        shaped2(
            "kernel_rows_exceed_input",
            (&[1, 4, 5, 7], &[6, 2, 6, 3]),
            valid,
        ),
        shaped2(
            "dilated_kernel_exceeds_input",
            (&[1, 4, 5, 7], &[6, 2, 2, 3]),
            words2(([1, 1], [0, 0], [1, 4]), 2, 2),
        ),
        // A zero-size kernel is refused by the candidate (core test); the pinned LibTorch raises
        // an exception the native recipe does not classify, so no scenario reaches it.
        shaped2("zero_length", (&[1, 4, 5, 0], &[6, 2, 2, 3]), defaults),
        shaped2("zero_rows", (&[1, 4, 0, 7], &[6, 2, 2, 3]), defaults),
        shaped2(
            "zero_output_channels",
            (&[1, 4, 5, 7], &[0, 2, 2, 3]),
            defaults,
        ),
    ];

    for (name, bias) in [
        ("bias_length", vec![7]),
        ("bias_scalar", vec![]),
        ("bias_matrix", vec![1, 6]),
    ] {
        let mut row = base2(name);
        row.bias_shape = Some(bias);
        refusals.push(row);
    }

    for (name, word) in [
        ("overflowing_dilation", 4),
        ("overflowing_dilation_columns", 5),
        ("overflowing_padding", 2),
        ("overflowing_padding_columns", 3),
    ] {
        let mut row = base2(name);
        row.words.0[word] = u64::MAX;
        refusals.push(row);
    }

    rows.extend(refusals.into_iter().map(refused));

    rows
}
