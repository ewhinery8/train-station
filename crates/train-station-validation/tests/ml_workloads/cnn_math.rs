//! Scalar cross-correlation and window sums; their transposes define the reverse pass.
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_validation::ml_workload::{CnnSpec, ConvLayer, PoolLayer};

#[derive(Clone, Debug)]
pub(super) struct Map {
    pub shape: [usize; 4],
    pub values: Vec<f64>,
}

impl Map {
    pub fn new(shape: [usize; 4], values: Vec<f64>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        Self { shape, values }
    }

    pub fn zeros(shape: [usize; 4]) -> Self {
        Self::new(shape, vec![0.0; shape.iter().product()])
    }

    #[inline]
    pub const fn index(&self, [sample, channel, row, column]: [usize; 4]) -> usize {
        ((sample * self.shape[1] + channel) * self.shape[2] + row) * self.shape[3] + column
    }
}

fn convolution_shape(input: &Map, layer: ConvLayer) -> [usize; 4] {
    let [batch, _, height, width] = input.shape;
    let extent = |length| {
        (length + 2 * layer.padding - layer.dilation * (layer.kernel - 1) - 1) / layer.stride + 1
    };
    [batch, layer.out_channels, extent(height), extent(width)]
}

/// Enumerate each real input/weight pair of the mathematical cross-correlation.
fn convolution_edges(input: &Map, layer: ConvLayer, mut edge: impl FnMut(usize, usize, usize)) {
    let [batch, channels, height, width] = input.shape;
    let shape = convolution_shape(input, layer);
    let per_group = channels / layer.groups;

    for sample in 0..batch {
        for output_channel in 0..layer.out_channels {
            let group = output_channel / (layer.out_channels / layer.groups);
            for row in 0..shape[2] {
                for column in 0..shape[3] {
                    let output =
                        ((sample * shape[1] + output_channel) * shape[2] + row) * shape[3] + column;
                    for channel in 0..per_group {
                        for vertical in 0..layer.kernel {
                            for horizontal in 0..layer.kernel {
                                let source_row = row * layer.stride + vertical * layer.dilation;
                                let source_column =
                                    column * layer.stride + horizontal * layer.dilation;

                                if source_row < layer.padding
                                    || source_column < layer.padding
                                    || source_row - layer.padding >= height
                                    || source_column - layer.padding >= width
                                {
                                    continue;
                                }

                                let source = input.index([
                                    sample,
                                    group * per_group + channel,
                                    source_row - layer.padding,
                                    source_column - layer.padding,
                                ]);

                                let weight = ((output_channel * per_group + channel)
                                    * layer.kernel
                                    + vertical)
                                    * layer.kernel
                                    + horizontal;
                                edge(output, source, weight);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn convolve(input: &Map, layer: ConvLayer, parameters: (&[f64], &[f64])) -> Map {
    let shape = convolution_shape(input, layer);
    let mut output = Map::zeros(shape);

    for (index, value) in output.values.iter_mut().enumerate() {
        *value = parameters.1[index / (shape[2] * shape[3]) % shape[1]];
    }

    convolution_edges(input, layer, |output_index, source, weight| {
        output.values[output_index] += input.values[source] * parameters.0[weight];
    });

    output
}

pub(super) fn convolution_vjp(
    (input, layer): (&Map, ConvLayer),
    weight: &[f64],
    seed: &Map,
) -> (Map, Vec<f64>, Vec<f64>) {
    let mut input_gradient = Map::zeros(input.shape);
    let mut weight_gradient = vec![0.0; weight.len()];
    let mut bias_gradient = vec![0.0; layer.out_channels];

    for (index, &value) in seed.values.iter().enumerate() {
        bias_gradient[index / (seed.shape[2] * seed.shape[3]) % seed.shape[1]] += value;
    }

    convolution_edges(input, layer, |output, source, index| {
        input_gradient.values[source] += seed.values[output] * weight[index];
        weight_gradient[index] += seed.values[output] * input.values[source];
    });

    (input_gradient, weight_gradient, bias_gradient)
}

pub(super) struct Pool {
    pub output: Map,
    // Each row contains the real source taps and their linear reverse coefficient.
    routes: Vec<Vec<(usize, f64)>>,
    input_shape: [usize; 4],
}

impl Pool {
    pub fn vjp(&self, seed: &Map) -> Map {
        let mut gradient = Map::zeros(self.input_shape);

        for (routes, &value) in self.routes.iter().zip(&seed.values) {
            for &(source, coefficient) in routes {
                gradient.values[source] += value * coefficient;
            }
        }

        gradient
    }
}

pub(super) fn pool(input: &Map, spec: &CnnSpec, maximum: bool) -> Pool {
    let layer: PoolLayer = if maximum {
        spec.max_pool
    } else {
        spec.avg_pool
    };
    let dilation = if maximum { spec.max_dilation } else { 1 };
    let ceil = if maximum {
        spec.max_ceil_mode
    } else {
        spec.avg_ceil_mode
    };

    let extent = |length: usize| {
        let reach = dilation * (layer.size - 1) + 1;
        let numerator = length + 2 * layer.border - reach;
        let count = if ceil {
            numerator.div_ceil(layer.step)
        } else {
            numerator / layer.step
        } + 1;
        count - usize::from(ceil && (count - 1) * layer.step >= length + layer.border)
    };

    let [batch, channels, height, width] = input.shape;
    let mut output = Map::zeros([batch, channels, extent(height), extent(width)]);
    let mut routes = Vec::with_capacity(output.values.len());

    for sample in 0..batch {
        for channel in 0..channels {
            for row in 0..output.shape[2] {
                for column in 0..output.shape[3] {
                    let mut taps = Vec::new();
                    let mut padded_count = 0;
                    for vertical in 0..layer.size {
                        for horizontal in 0..layer.size {
                            let source_row = row * layer.step + vertical * dilation;
                            let source_column = column * layer.step + horizontal * dilation;
                            if source_row < height + 2 * layer.border
                                && source_column < width + 2 * layer.border
                            {
                                padded_count += 1;
                            }
                            if source_row >= layer.border
                                && source_column >= layer.border
                                && source_row - layer.border < height
                                && source_column - layer.border < width
                            {
                                taps.push(input.index([
                                    sample,
                                    channel,
                                    source_row - layer.border,
                                    source_column - layer.border,
                                ]));
                            }
                        }
                    }

                    let index = output.index([sample, channel, row, column]);
                    let route = if maximum {
                        let mut best = taps[0];
                        for &tap in &taps[1..] {
                            if input.values[tap] > input.values[best] {
                                best = tap;
                            }
                        }
                        output.values[index] = input.values[best];
                        vec![(best, 1.0)]
                    } else {
                        let count = if spec.divisor == AverageDivisor::IncludePad {
                            padded_count
                        } else {
                            taps.len()
                        };
                        let divisor = spec
                            .divisor_override
                            .map_or(count as f64, |value| value as f64);
                        output.values[index] =
                            taps.iter().map(|&tap| input.values[tap]).sum::<f64>() / divisor;
                        taps.into_iter().map(|tap| (tap, 1.0 / divisor)).collect()
                    };
                    routes.push(route);
                }
            }
        }
    }

    Pool {
        output,
        routes,
        input_shape: input.shape,
    }
}

pub(super) fn gelu(value: f64) -> (f64, f64) {
    let scale = (2.0 / std::f64::consts::PI).sqrt();
    let tangent = (scale * (value + 0.044715 * value.powi(3))).tanh();
    let slope = scale * (1.0 + 3.0 * 0.044715 * value * value);
    (
        0.5 * value * (1.0 + tangent),
        0.5 * (1.0 + tangent) + 0.5 * value * (1.0 - tangent * tangent) * slope,
    )
}
