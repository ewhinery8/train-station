//! The direct f64 cross-correlation reference for the convolution blocks: the option cases, the
//! scalar reference, and the builders that realize each case as a layer.
#![allow(dead_code)]
use train_station::{ConvOptions, ConvPadding, Tensor, TensorError};
use train_station_examples::layers::conv::{Conv1d, Conv2d, ConvSpec};
use train_station_examples::store::{Builder, Initializer, Parameters};

use super::filled;

#[derive(Clone)]
pub enum Pad {
    Zeros(Vec<usize>),
    Same,
}

#[derive(Clone)]
pub struct Case {
    pub name: &'static str,
    pub batch: usize,
    pub channels: (usize, usize),
    pub groups: usize,
    pub spatial: Vec<usize>,
    pub kernel: Vec<usize>,
    pub stride: Vec<usize>,
    pub pad: Pad,
    pub dilation: Vec<usize>,
    pub bias: bool,
}

impl Case {
    fn left_padding(&self) -> Vec<usize> {
        match &self.pad {
            Pad::Zeros(padding) => padding.clone(),
            // Total padding dilation * (kernel - 1), the extra element on the right.
            Pad::Same => (0..self.kernel.len())
                .map(|axis| self.dilation[axis] * (self.kernel[axis] - 1) / 2)
                .collect(),
        }
    }

    fn total_padding(&self, axis: usize) -> usize {
        match &self.pad {
            Pad::Zeros(padding) => 2 * padding[axis],
            Pad::Same => self.dilation[axis] * (self.kernel[axis] - 1),
        }
    }

    pub fn output_spatial(&self) -> Vec<usize> {
        (0..self.spatial.len())
            .map(|axis| {
                (self.spatial[axis] + self.total_padding(axis)
                    - self.dilation[axis] * (self.kernel[axis] - 1)
                    - 1)
                    / self.stride[axis]
                    + 1
            })
            .collect()
    }

    pub fn weight_dims(&self) -> Vec<usize> {
        let mut dims = vec![self.channels.1, self.channels.0 / self.groups];
        dims.extend(&self.kernel);
        dims
    }
}

fn decode(mut flat: usize, extents: &[usize]) -> Vec<usize> {
    let mut index = vec![0; extents.len()];
    for axis in (0..extents.len()).rev() {
        index[axis] = flat % extents[axis];
        flat /= extents[axis];
    }
    index
}

/// Direct cross-correlation in f64. `flip` reverses the kernel (true convolution): the planted
/// fault the checks must reject.
pub fn convolve(
    case: &Case,
    (input, weight, bias): (&[f64], &[f64], Option<&[f64]>),
    flip: bool,
) -> Vec<f64> {
    let (in_channels, out_channels) = case.channels;
    let per_group = in_channels / case.groups;
    let out_per_group = out_channels / case.groups;
    let out_spatial = case.output_spatial();
    let left = case.left_padding();

    let (spatial_total, kernel_total, out_total) = (
        case.spatial.iter().product::<usize>(),
        case.kernel.iter().product::<usize>(),
        out_spatial.iter().product::<usize>(),
    );

    let mut output = vec![0.0; case.batch * out_channels * out_total];
    for sample in 0..case.batch {
        for out in 0..out_channels {
            let group = out / out_per_group;
            for position in 0..out_total {
                let at = decode(position, &out_spatial);
                let mut sum = bias.map_or(0.0, |bias| bias[out]);
                for channel in 0..per_group {
                    for tap in 0..kernel_total {
                        let offset = decode(tap, &case.kernel);
                        let mut inside = true;
                        let mut source = 0;

                        for axis in 0..at.len() {
                            let coordinate = (at[axis] * case.stride[axis]
                                + offset[axis] * case.dilation[axis])
                                as i64
                                - left[axis] as i64;
                            if coordinate < 0 || coordinate >= case.spatial[axis] as i64 {
                                inside = false;
                                break;
                            }
                            source = source * case.spatial[axis] + coordinate as usize;
                        }

                        if !inside {
                            continue;
                        }

                        let kernel_flat = if flip { kernel_total - 1 - tap } else { tap };
                        sum += input[(sample * in_channels + group * per_group + channel)
                            * spatial_total
                            + source]
                            * weight[(out * per_group + channel) * kernel_total + kernel_flat];
                    }
                }

                output[(sample * out_channels + out) * out_total + position] = sum;
            }
        }
    }

    output
}

type Forward = Box<dyn Fn(&Parameters, &Tensor) -> Result<Tensor, TensorError>>;

fn array<const D: usize>(values: &[usize]) -> [usize; D] {
    std::array::from_fn(|axis| values[axis])
}

fn options<const D: usize>(case: &Case) -> ConvOptions<D> {
    ConvOptions::new()
        .with_stride(array(&case.stride))
        .with_padding(match &case.pad {
            Pad::Zeros(padding) => ConvPadding::Zeros(array(padding)),
            Pad::Same => ConvPadding::Same,
        })
        .with_dilation(array(&case.dilation))
        .with_groups(case.groups)
}

pub fn spec<const D: usize>(case: &Case) -> ConvSpec<D> {
    ConvSpec {
        input_channels: case.channels.0,
        output_channels: case.channels.1,
        kernel: array(&case.kernel),
        options: options(case),
        bias: case.bias,
    }
}

pub fn build(case: &Case, seed: u64) -> (Parameters, Forward) {
    let mut builder = Builder::new(Initializer::random(seed));
    let forward: Forward = match case.spatial.len() {
        1 => {
            let layer = Conv1d::new(&mut builder, "c", spec::<1>(case)).unwrap();
            Box::new(move |store, input| layer.forward(store, input))
        }
        2 => {
            let layer = Conv2d::new(&mut builder, "c", spec::<2>(case)).unwrap();
            Box::new(move |store, input| layer.forward(store, input))
        }
        _ => unreachable!(),
    };

    let mut store = builder.finish();
    filled(&mut store, seed * 10);
    (store, forward)
}

pub fn cases() -> Vec<Case> {
    let base = |name| Case {
        name,
        batch: 2,
        channels: (3, 4),
        groups: 1,
        spatial: vec![9],
        kernel: vec![3],
        stride: vec![1],
        pad: Pad::Zeros(vec![0]),
        dilation: vec![1],
        bias: true,
    };
    let base2 = |name| Case {
        name,
        spatial: vec![7, 6],
        kernel: vec![3, 2],
        stride: vec![1, 1],
        pad: Pad::Zeros(vec![0, 0]),
        dilation: vec![1, 1],
        ..base(name)
    };
    vec![
        Case {
            stride: vec![2],
            pad: Pad::Zeros(vec![1]),
            ..base("1d stride 2 padding 1")
        },
        Case {
            dilation: vec![2],
            pad: Pad::Zeros(vec![2]),
            bias: false,
            ..base("1d dilation 2 padding 2 no bias")
        },
        Case {
            channels: (4, 6),
            groups: 2,
            kernel: vec![2],
            spatial: vec![6],
            ..base("1d groups 2")
        },
        Case {
            channels: (4, 4),
            groups: 4,
            stride: vec![2],
            pad: Pad::Zeros(vec![1]),
            dilation: vec![2],
            ..base("1d depthwise stride 2 padding 1 dilation 2")
        },
        Case {
            channels: (3, 6),
            groups: 3,
            bias: false,
            ..base("1d depthwise multiplier 2 no bias")
        },
        Case {
            channels: (4, 4),
            groups: 2,
            stride: vec![2],
            pad: Pad::Zeros(vec![2]),
            dilation: vec![2],
            spatial: vec![10],
            ..base("1d stride dilation padding groups together")
        },
        Case {
            kernel: vec![4],
            pad: Pad::Same,
            ..base("1d same, even kernel puts the extra padding on the right")
        },
        Case {
            stride: vec![2, 1],
            pad: Pad::Zeros(vec![1, 0]),
            ..base2("2d asymmetric stride and padding")
        },
        Case {
            dilation: vec![2, 3],
            pad: Pad::Zeros(vec![2, 1]),
            kernel: vec![2, 2],
            spatial: vec![8, 9],
            ..base2("2d dilation [2, 3]")
        },
        Case {
            channels: (4, 6),
            groups: 2,
            bias: false,
            ..base2("2d groups 2 no bias")
        },
        Case {
            channels: (4, 4),
            groups: 4,
            stride: vec![2, 2],
            pad: Pad::Zeros(vec![1, 1]),
            ..base2("2d depthwise stride 2 padding 1")
        },
        Case {
            channels: (4, 6),
            groups: 2,
            stride: vec![2, 2],
            pad: Pad::Zeros(vec![1, 2]),
            dilation: vec![2, 1],
            kernel: vec![3, 3],
            spatial: vec![8, 7],
            ..base2("2d stride dilation padding groups together")
        },
        Case {
            kernel: vec![3, 2],
            pad: Pad::Same,
            ..base2("2d same")
        },
        Case {
            batch: 1,
            channels: (1, 1),
            kernel: vec![1, 1],
            ..base2("2d 1x1 single channel")
        },
    ]
}

pub fn split<'a>(point: &'a [f64], case: &Case) -> (&'a [f64], &'a [f64], Option<&'a [f64]>) {
    let input_len = case.batch * case.channels.0 * case.spatial.iter().product::<usize>();
    let weight_len = case.weight_dims().iter().product::<usize>();
    let (input, rest) = point.split_at(input_len);
    let (weight, bias) = rest.split_at(weight_len);

    (input, weight, case.bias.then_some(bias))
}
