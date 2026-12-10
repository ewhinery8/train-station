//! The independent f64 reference of the pooling workload: grouped convolution, GELU, pooling
//! windows and the first update's pooled maps.
use super::*;

pub(super) fn reals(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

/// A `[batch, channels, height, width]` map in f64.
pub(super) struct Maps {
    values: Vec<f64>,
    shape: [usize; 4],
}

impl Maps {
    fn at(&self, [batch, channel, y, x]: [usize; 4]) -> f64 {
        let [_, channels, height, width] = self.shape;
        self.values[((batch * channels + channel) * height + y) * width + x]
    }

    /// The value at signed spatial coordinates, `None` outside the map.
    fn real(&self, [batch, channel]: [usize; 2], [y, x]: [isize; 2]) -> Option<f64> {
        let [_, _, height, width] = self.shape;
        (y >= 0 && x >= 0 && (y as usize) < height && (x as usize) < width)
            .then(|| self.at([batch, channel, y as usize, x as usize]))
    }

    fn map(&self, change: impl Fn(f64) -> f64) -> Self {
        Self {
            values: self.values.iter().map(|&value| change(value)).collect(),
            shape: self.shape,
        }
    }
}

/// Direct grouped convolution with zero padding.
fn convolve(input: &Maps, (weight, bias): (&[f64], &[f64]), layer: ConvLayer) -> Maps {
    let [batch, channels, height, width] = input.shape;
    let span = |length: usize| {
        (length + 2 * layer.padding - layer.dilation * (layer.kernel - 1) - 1) / layer.stride + 1
    };
    let (out_height, out_width) = (span(height), span(width));
    let per_group = channels / layer.groups;
    let outputs_per_group = layer.out_channels / layer.groups;
    let mut values = Vec::new();

    for item in 0..batch {
        for (out, offset) in bias.iter().enumerate() {
            let first = out / outputs_per_group * per_group;
            for y in 0..out_height {
                for x in 0..out_width {
                    let mut sum = *offset;
                    for local in 0..per_group {
                        for (ky, kx) in (0..layer.kernel)
                            .flat_map(|ky| (0..layer.kernel).map(move |kx| (ky, kx)))
                        {
                            let at = |origin: usize, tap: usize| {
                                (origin * layer.stride + tap * layer.dilation) as isize
                                    - layer.padding as isize
                            };
                            let weight_at =
                                ((out * per_group + local) * layer.kernel + ky) * layer.kernel + kx;
                            if let Some(value) =
                                input.real([item, first + local], [at(y, ky), at(x, kx)])
                            {
                                sum += weight[weight_at] * value;
                            }
                        }
                    }
                    values.push(sum);
                }
            }
        }
    }

    Maps {
        values,
        shape: [batch, layer.out_channels, out_height, out_width],
    }
}

fn gelu(value: f64) -> f64 {
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (value + 0.044715 * value.powi(3));
    0.5 * value * (1.0 + inner.tanh())
}

/// One pooled map: for every window, `reduce` gets the real values it covers and the count of
/// taps inside the padded input (the include-pad divisor), per axis.
fn pool(
    input: &Maps,
    (layer, dilation, ceil): (PoolLayer, usize, bool),
    reduce: impl Fn(&[f64], usize) -> f64,
) -> Maps {
    let [batch, channels, height, width] = input.shape;
    let sizes = [height, width].map(|length| pytorch_length(length, layer, (dilation, ceil)));
    let tap = |origin: usize, kernel: usize| {
        (origin * layer.step + kernel * dilation) as isize - layer.border as isize
    };
    let mut values = Vec::new();
    for (item, channel) in
        (0..batch).flat_map(|item| (0..channels).map(move |channel| (item, channel)))
    {
        for y in 0..sizes[0] {
            for x in 0..sizes[1] {
                let mut real = Vec::new();
                let mut padded = [0, 0];

                for ky in 0..layer.size {
                    padded[0] += usize::from(tap(y, ky) < (height + layer.border) as isize);
                    padded[1] += usize::from(tap(x, ky) < (width + layer.border) as isize);
                    for kx in 0..layer.size {
                        real.extend(input.real([item, channel], [tap(y, ky), tap(x, kx)]));
                    }
                }

                values.push(reduce(&real, padded[0] * padded[1]));
            }
        }
    }

    Maps {
        values,
        shape: [batch, channels, sizes[0], sizes[1]],
    }
}

pub(super) fn segment(spec: &WorkloadSpec, values: &[f32], name: &str) -> Vec<f32> {
    let mut offset = 0;
    for segment in spec.layout() {
        if segment.step == 0 && segment.name == name {
            return values[offset..offset + segment.len].to_vec();
        }
        offset += segment.len;
    }

    panic!("no segment {name}");
}

pub(super) fn assert_close(got: &[f32], want: &Maps, what: &str) {
    assert_eq!(got.len(), want.values.len(), "{what} length");

    for (index, (&got, &want)) in got.iter().zip(&want.values).enumerate() {
        let got = f64::from(got);
        assert!(
            (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
            "{what}[{index}]: {got} against {want}"
        );
    }
}

/// The first update's two pooled maps from the imported values alone, in f64.
pub(super) fn reference(cnn: &CnnSpec, data: &[Tensor], pooled: &[f32]) -> (Maps, Maps) {
    let input = Maps {
        values: reals(&data[6]),
        shape: [cnn.batch, cnn.input_channels, cnn.height, cnn.width],
    };

    let (first_weight, first_bias) = (reals(&data[0]), reals(&data[1]));
    let hidden = convolve(&input, (&first_weight, &first_bias), cnn.conv1).map(f64::tanh);

    let maxed = pool(
        &hidden,
        (cnn.max_pool, cnn.max_dilation, cnn.max_ceil_mode),
        |real, _| real.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );

    // The second block starts from the candidate's own pooled map, checked just before.
    assert_eq!(pooled.len(), maxed.values.len(), "pooled length");
    let shape = maxed.shape;
    let candidate = Maps {
        values: pooled.iter().copied().map(f64::from).collect(),
        shape,
    };

    let (second_weight, second_bias) = (reals(&data[2]), reals(&data[3]));
    let mut second = convolve(&candidate, (&second_weight, &second_bias), cnn.conv2).map(gelu);

    if cnn.residual {
        for (value, skip) in second.values.iter_mut().zip(&candidate.values) {
            *value += skip;
        }
    }

    let averaged = pool(
        &second,
        (cnn.avg_pool, 1, cnn.avg_ceil_mode),
        |real, include_pad| {
            let sum: f64 = real.iter().sum();
            let divisor = match (cnn.divisor_override, cnn.divisor) {
                (Some(fixed), _) => fixed as f64,
                (None, AverageDivisor::IncludePad) => include_pad as f64,
                (None, AverageDivisor::ExcludePad) => real.len() as f64,
            };
            sum / divisor
        },
    );

    (maxed, averaged)
}
