//! Fused library operations against their readable compositions and independent f64 references:
//! the contract the `ease_vs_speed` tutorial relies on, in values, gradients and planted faults.
mod support;

use train_station::{AttentionOptions, ConvOptions, Tensor};
use train_station_examples::layers::attention::causal_mask;
use train_station_examples::layers::composed::{
    attention_composed, conv2d_composed, group_norm_composed,
};
use train_station_examples::layers::norm::EPSILON;
use train_station_examples::losses::cross_entropy;

use support::{
    TOLERANCE, assert_close, assert_detected, assert_gradient, numeric_gradient, tensor, values,
    wide,
};

type Build<'a> = &'a dyn Fn(&[Tensor]) -> Tensor;

/// Largest `|left - right| / (1 + |right|)` over two same-shape Tensors.
fn relative(left: &Tensor, right: &Tensor) -> f64 {
    values(left)
        .iter()
        .zip(values(right))
        .map(|(&first, second)| {
            (f64::from(first) - f64::from(second)).abs() / (1.0 + f64::from(second).abs())
        })
        .fold(0.0, f64::max)
}

/// Gradients of `sum(build(inputs) * weights)` with respect to each input.
fn gradient_of(build: Build<'_>, inputs: &[Tensor], weights: &Tensor) -> Vec<Tensor> {
    let leaves: Vec<Tensor> = inputs
        .iter()
        .map(|input| input.detach().requires_grad(true).unwrap())
        .collect();

    build(&leaves)
        .mul(weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    leaves.iter().map(|leaf| leaf.grad().unwrap()).collect()
}

#[test]
fn cross_entropy_fused_and_composed_match_f64_values_and_closed_form_gradients() {
    let logits = tensor(&[5, 4], 3);
    let classes = [2i64, 0, 3, 3, 1];
    let labels = Tensor::from_slice(&classes).unwrap();
    let data = wide(&logits);

    let (mut loss, mut slope) = (0.0, vec![0.0; data.len()]);
    for (row, &class) in classes.iter().enumerate() {
        let line = &data[row * 4..row * 4 + 4];
        let top = line.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = line.iter().map(|value| (value - top).exp()).sum();
        loss -= (line[class as usize] - top - total.ln()) / 5.0;
        for (column, value) in line.iter().enumerate() {
            let probability = (value - top).exp() / total;
            slope[row * 4 + column] =
                (probability - f64::from(u8::from(column == class as usize))) / 5.0;
        }
    }

    let variants: [fn(&Tensor, &Tensor) -> Tensor; 2] = [
        |logits, classes| logits.cross_entropy(classes).unwrap(),
        |logits, classes| cross_entropy(logits, classes).unwrap(),
    ];

    for build in variants {
        assert_close(&values(&build(&logits, &labels)), &[loss], "loss");
        let leaf = logits.detach().requires_grad(true).unwrap();
        build(&leaf, &labels).backward().unwrap();
        assert_gradient(&values(&leaf.grad().unwrap()), &slope, "d loss / d logits");
    }
}

/// `query`, `key`, `value` rows of one head and the `(length, width)` they share.
struct Head<'a> {
    query: &'a [f64],
    key: &'a [f64],
    value: &'a [f64],
    length: usize,
    width: usize,
}

/// `softmax(q kᵀ / sqrt(d)) v` for one head, lower-triangular mask, in f64.
fn attention_f64(head: &Head<'_>) -> Vec<f64> {
    let (length, width) = (head.length, head.width);
    let mut out = vec![0.0; length * width];

    for row in 0..length {
        let score = |column: usize| -> f64 {
            (0..width)
                .map(|unit| head.query[row * width + unit] * head.key[column * width + unit])
                .sum::<f64>()
                / (width as f64).sqrt()
        };

        let top = (0..=row).map(score).fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = (0..=row).map(|column| (score(column) - top).exp()).sum();

        for unit in 0..width {
            out[row * width + unit] = (0..=row)
                .map(|column| {
                    (score(column) - top).exp() / total * head.value[column * width + unit]
                })
                .sum();
        }
    }
    out
}

#[test]
fn causal_attention_fused_and_composed_match_f64_in_value_and_gradient() {
    let (length, width) = (4, 3);
    let shape = [1, 1, length, width];
    let inputs = [tensor(&shape, 1), tensor(&shape, 2), tensor(&shape, 3)];

    let fused = |tensors: &[Tensor]| {
        tensors[0]
            .scaled_dot_product_attention_with(
                &tensors[1],
                &tensors[2],
                None,
                AttentionOptions::new().with_causal(true),
            )
            .unwrap()
    };
    let composed = |tensors: &[Tensor]| {
        attention_composed((&tensors[0], &tensors[1], &tensors[2]), true).unwrap()
    };

    let data: Vec<Vec<f64>> = inputs.iter().map(wide).collect();
    let head = Head {
        query: &data[0],
        key: &data[1],
        value: &data[2],
        length,
        width,
    };
    let reference = attention_f64(&head);

    let weights = tensor(&[1, 1, length, width], 4);
    let flat: Vec<f64> = data.iter().flatten().copied().collect();
    let mix = wide(&weights);

    let loss = |point: &[f64]| -> f64 {
        let size = length * width;
        attention_f64(&Head {
            query: &point[..size],
            key: &point[size..2 * size],
            value: &point[2 * size..],
            length,
            width,
        })
        .iter()
        .zip(&mix)
        .map(|(output, weight)| output * weight)
        .sum()
    };

    let numeric = numeric_gradient(&loss, &flat);
    for (name, build) in [("fused", &fused as Build<'_>), ("composed", &composed)] {
        assert_close(&values(&build(&inputs)), &reference, name);
        let gradients: Vec<f32> = gradient_of(build, &inputs, &weights)
            .iter()
            .flat_map(values)
            .collect();
        assert_gradient(&gradients, &numeric, name);
    }

    // A composition that forgets the 1/sqrt(d) scale is far outside the shared limits.
    let unscaled = |tensors: &[Tensor]| {
        let scores = tensors[0]
            .matmul(&tensors[1].transpose(-2, -1).unwrap())
            .unwrap();
        let blocked = Tensor::scalar(f32::NEG_INFINITY).unwrap();
        scores
            .where_cond(&causal_mask(length).unwrap(), &blocked)
            .unwrap()
            .softmax(-1)
            .unwrap()
            .matmul(&tensors[2])
            .unwrap()
    };

    assert_detected(
        "a composed attention without the scale",
        (
            relative(&fused(&inputs), &composed(&inputs)) <= TOLERANCE,
            relative(&fused(&inputs), &unscaled(&inputs)) <= TOLERANCE,
        ),
    );
}

/// Valid stride-one convolution `[1, C, H, W]` by `[O, C, 3, 3]` plus bias, in f64.
fn conv_f64(input: &[f64], (weight, bias): (&[f64], &[f64]), edge: usize) -> Vec<f64> {
    let (outputs, channels, kernel) = (bias.len(), weight.len() / bias.len() / 9, 3);
    let out_edge = edge - kernel + 1;
    let mut out = vec![0.0; outputs * out_edge * out_edge];

    for output in 0..outputs {
        for row in 0..out_edge {
            for column in 0..out_edge {
                let mut sum = bias[output];
                for channel in 0..channels {
                    for dy in 0..kernel {
                        for dx in 0..kernel {
                            sum += input[(channel * edge + row + dy) * edge + column + dx]
                                * weight
                                    [((output * channels + channel) * kernel + dy) * kernel + dx];
                        }
                    }
                }
                out[(output * out_edge + row) * out_edge + column] = sum;
            }
        }
    }
    out
}

#[test]
fn conv2d_fused_and_composed_match_f64_in_value_and_gradient() {
    let inputs = [
        tensor(&[1, 2, 4, 4], 5),
        tensor(&[2, 2, 3, 3], 6),
        tensor(&[2], 7),
    ];

    let fused = |tensors: &[Tensor]| {
        tensors[0]
            .conv2d(&tensors[1], Some(&tensors[2]), ConvOptions::default())
            .unwrap()
    };
    let composed = |tensors: &[Tensor]| {
        conv2d_composed(&tensors[0], (&tensors[1], Some(&tensors[2]))).unwrap()
    };

    let data: Vec<Vec<f64>> = inputs.iter().map(wide).collect();
    let reference = conv_f64(&data[0], (&data[1], &data[2]), 4);

    let weights = tensor(&[1, 2, 2, 2], 8);
    let mix = wide(&weights);
    let flat: Vec<f64> = data.iter().flatten().copied().collect();

    let loss = |point: &[f64]| -> f64 {
        conv_f64(&point[..32], (&point[32..68], &point[68..]), 4)
            .iter()
            .zip(&mix)
            .map(|(output, weight)| output * weight)
            .sum()
    };

    let numeric = numeric_gradient(&loss, &flat);
    for (name, build) in [("fused", &fused as Build<'_>), ("composed", &composed)] {
        assert_close(&values(&build(&inputs)), &reference, name);
        let gradients: Vec<f32> = gradient_of(build, &inputs, &weights)
            .iter()
            .flat_map(values)
            .collect();
        assert_gradient(&gradients, &numeric, name);
    }

    // A composition that swaps the kernel's two spatial axes computes a different function.
    let swapped = |tensors: &[Tensor]| {
        let taps = tensors[1].transpose(2, 3).unwrap().contiguous().unwrap();
        conv2d_composed(&tensors[0], (&taps, Some(&tensors[2]))).unwrap()
    };

    assert_detected(
        "a composed convolution with transposed taps",
        (
            relative(&fused(&inputs), &composed(&inputs)) <= TOLERANCE,
            relative(&fused(&inputs), &swapped(&inputs)) <= TOLERANCE,
        ),
    );
}

/// Group normalization of `[N, C, S]` in f64: per sample and group, subtract the mean, divide by
/// the biased standard deviation, then apply the channel gain and shift.
fn group_norm_f64(input: &[f64], (gain, shift): (&[f64], &[f64]), groups: usize) -> Vec<f64> {
    let channels = gain.len();
    let samples = input.len() / (channels * 4);
    let per_group = channels / groups * 4;
    let mut out = vec![0.0; input.len()];

    for sample in 0..samples {
        for group in 0..groups {
            let start = (sample * channels) * 4 + group * per_group;
            let cell = &input[start..start + per_group];

            let mean = cell.iter().sum::<f64>() / per_group as f64;
            let variance =
                cell.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / per_group as f64;
            let scale = 1.0 / (variance + f64::from(EPSILON)).sqrt();

            for (offset, value) in cell.iter().enumerate() {
                let channel = group * (channels / groups) + offset / 4;
                out[start + offset] = (value - mean) * scale * gain[channel] + shift[channel];
            }
        }
    }
    out
}

#[test]
fn group_norm_composition_matches_f64_in_value_and_gradient_for_every_group_count() {
    for groups in [1, 2, 4] {
        let inputs = [
            tensor(&[2, 4, 2, 2], 11),
            tensor(&[4], 12),
            tensor(&[4], 13),
        ];

        let build = |tensors: &[Tensor]| {
            group_norm_composed(&tensors[0], groups, (&tensors[1], &tensors[2])).unwrap()
        };

        let data: Vec<Vec<f64>> = inputs.iter().map(wide).collect();
        let reference = group_norm_f64(&data[0], (&data[1], &data[2]), groups);
        assert_close(&values(&build(&inputs)), &reference, "group norm");

        let weights = tensor(&[2, 4, 2, 2], 14);
        let mix = wide(&weights);
        let flat: Vec<f64> = data.iter().flatten().copied().collect();

        let loss = |point: &[f64]| -> f64 {
            group_norm_f64(&point[..32], (&point[32..36], &point[36..]), groups)
                .iter()
                .zip(&mix)
                .map(|(output, weight)| output * weight)
                .sum()
        };

        let actual: Vec<f32> = gradient_of(&build, &inputs, &weights)
            .iter()
            .flat_map(values)
            .collect();

        assert_gradient(
            &actual,
            &numeric_gradient(&loss, &flat),
            "group norm gradients",
        );
    }
}
