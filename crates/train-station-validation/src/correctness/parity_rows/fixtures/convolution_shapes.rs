//! Small integer convolutions define every geometry without wrapping or rounding ambiguity.

use crate::contract::ConvWords;
use crate::correctness::parity_rows::scenario::{Scenario, Values};

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    ["i8", "u8", "i16", "i32", "i64"]
        .into_iter()
        .flat_map(|dtype| {
            [
                "shape_unbatched",
                "shape_stride",
                "shape_dilation",
                "shape_depthwise",
                "shape_same_padding",
            ]
            .into_iter()
            .map(move |name| make(family, dtype, name))
        })
        .collect()
}

fn make(family: &str, dtype: &'static str, name: &'static str) -> Scenario {
    let dimension = if family == "conv1d" { 1 } else { 2 };
    let unbatched = name == "shape_unbatched";
    let groups = if name == "shape_depthwise" { 2 } else { 1 };
    let outputs = if groups == 2 { 4 } else { 2 };

    let phase = match name {
        "shape_unbatched" => 0,
        "shape_stride" => 1,
        "shape_dilation" => 2,
        "shape_depthwise" => 3,
        "shape_same_padding" => 4,
        _ => unreachable!(),
    };

    let mut input_shape = if unbatched { vec![] } else { vec![1] };
    input_shape.push(2);
    input_shape.extend_from_slice(if dimension == 1 { &[5] } else { &[4, 5] });

    let mut weight_shape = vec![outputs, 2 / groups];
    weight_shape.extend(std::iter::repeat_n(2, dimension));

    let input = Values::new(
        &input_shape,
        &(0..input_shape.iter().product())
            .map(|index| (((index + phase) % 5) as f64, 0.0))
            .collect::<Vec<_>>(),
    );

    let weight = Values::new(
        &weight_shape,
        &(0..weight_shape.iter().product())
            .map(|index| ((index % 3) as f64, 0.0))
            .collect::<Vec<_>>(),
    );

    let bias = Values::new(
        &[outputs],
        &(0..outputs)
            .map(|index| ((index + 1) as f64, 0.0))
            .collect::<Vec<_>>(),
    );

    let mut words = ConvWords::default().0;
    for axis in 0..dimension {
        words[axis] = if name == "shape_stride" { 2 } else { 1 };
        words[4 + axis] = if name == "shape_dilation" { 2 } else { 1 };
    }

    words[6] = groups as u64;
    words[7] = u64::from(name == "shape_same_padding");
    let inputs = vec![input, weight, bias];

    Scenario {
        fixture_name: name,
        family: if dimension == 1 { "conv1d" } else { "conv2d" },
        dtype,
        output_dtype: dtype,
        output: definition(&inputs, dimension, &words),
        inputs,
        attributes: ConvWords(words).encode(),
        seed: Values::new(&[], &[]),
        gradients: vec![],
        gradient: false,
    }
}

fn definition(inputs: &[Values], dimension: usize, words: &[u64; 8]) -> Values {
    let [input, weight, bias] = inputs else {
        unreachable!()
    };

    let rank = input.shape.len();
    let channels = input.shape[rank - dimension - 1];
    let outputs = weight.shape[0];
    let width = input.shape[rank - 1];

    let height = if dimension == 1 {
        1
    } else {
        input.shape[rank - 2]
    };

    let kernel_width = *weight.shape.last().unwrap();
    let kernel_height = if dimension == 1 { 1 } else { weight.shape[2] };

    let stride = [
        if dimension == 1 { 1 } else { words[0] as usize },
        words[dimension - 1] as usize,
    ];

    let dilation = [
        if dimension == 1 { 1 } else { words[4] as usize },
        words[3 + dimension] as usize,
    ];

    let effective = [
        (kernel_height - 1) * dilation[0] + 1,
        (kernel_width - 1) * dilation[1] + 1,
    ];

    let same = words[7] == 1;
    let padding = if same {
        [(effective[0] - 1) / 2, (effective[1] - 1) / 2]
    } else {
        [0, 0]
    };

    let output_height = if same {
        height
    } else {
        (height - effective[0]) / stride[0] + 1
    };

    let output_width = if same {
        width
    } else {
        (width - effective[1]) / stride[1] + 1
    };

    let groups = words[6] as usize;
    let channels_per_group = channels / groups;
    let mut values = vec![];
    for output in 0..outputs * output_height * output_width {
        let output_channel = output / (output_height * output_width);
        let output_row = output / output_width % output_height;
        let output_column = output % output_width;

        let mut total = bias.values[output_channel].0;

        for channel in 0..channels_per_group {
            let source_channel = output_channel / (outputs / groups) * channels_per_group + channel;
            for kernel in 0..kernel_height * kernel_width {
                let row = (output_row * stride[0] + kernel / kernel_width * dilation[0]) as isize
                    - padding[0] as isize;
                let column = (output_column * stride[1] + kernel % kernel_width * dilation[1])
                    as isize
                    - padding[1] as isize;

                if row < 0 || column < 0 || row >= height as isize || column >= width as isize {
                    continue;
                }

                let source = (source_channel * height + row as usize) * width + column as usize;
                let factor =
                    (output_channel * channels_per_group + channel) * kernel_height * kernel_width
                        + kernel;

                total += input.values[source].0 * weight.values[factor].0;
            }
        }

        assert!(total < 128.0);
        values.push((total, 0.0));
    }

    let mut shape = if rank == dimension + 1 {
        vec![]
    } else {
        vec![1]
    };
    shape.push(outputs);
    if dimension == 2 {
        shape.push(output_height);
    }
    shape.push(output_width);

    Values::new(&shape, &values)
}
