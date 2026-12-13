//! Convolution layers, one-dimensional and two-dimensional. Weight `[out_channels,
//! in_channels / groups, k...]`, optional bias `[out_channels]`, input `[batch, in_channels,
//! length...]` in logical NC... order (a missing batch axis is allowed by the library). The
//! physical layout of the input does not matter: strided (for example channels-last) storage
//! is read in place.
//!
//! The layer carries the library's complete option set in [`ConvSpec`]: stride, zero padding
//! (`Zeros`, `Same` for stride one, or `Valid`), dilation and groups. For each spatial axis the
//! output length is `floor((length + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1`.
//! Groups split the channels into independent convolutions: `groups = 1` is the dense layer,
//! `groups = input_channels = output_channels` is depthwise, and `output_channels` must be a
//! multiple of `groups` (a depthwise multiplier). Every parameter and the input receive
//! gradients through the library's convolution VJP; nothing here is a host loop.
use train_station::{ConvOptions, ConvPadding, Tensor, TensorError};

use crate::ExampleError;
use crate::store::{Builder, Param, Parameters};

/// The common description: square kernel, stride one, dilation one, one group, with bias.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvShape {
    pub input_channels: usize,
    pub output_channels: usize,
    pub kernel: usize,
    pub padding: ConvPadding<2>,
}

/// Everything that defines a `D`-dimensional convolution layer's parameters and geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvSpec<const D: usize> {
    pub input_channels: usize,
    pub output_channels: usize,
    pub kernel: [usize; D],
    pub options: ConvOptions<D>,
    /// Whether the layer has a per-output-channel bias.
    pub bias: bool,
}

impl From<ConvShape> for ConvSpec<2> {
    fn from(shape: ConvShape) -> Self {
        Self {
            input_channels: shape.input_channels,
            output_channels: shape.output_channels,
            kernel: [shape.kernel; 2],
            options: (ConvOptions::default()).with_padding(shape.padding),
            bias: true,
        }
    }
}

/// A `D`-dimensional convolution layer: [`Param`] handles into the [`Parameters`] plus the options.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Conv<const D: usize> {
    pub weight: Param,
    /// `None` for a layer built without bias.
    pub bias: Option<Param>,
    pub options: ConvOptions<D>,
}

/// `[N, C_in, L] -> [N, C_out, L']`.
pub type Conv1d = Conv<1>;
/// `[N, C_in, H, W] -> [N, C_out, H', W']`.
pub type Conv2d = Conv<2>;

impl<const D: usize> Conv<D> {
    /// The weight's standard deviation is `1/sqrt(fan_in)` with `fan_in = input_channels /
    /// groups * prod(kernel)`; the bias, when present, starts at zero. Channel counts that
    /// groups do not divide, and zero extents, are rejected here because they would otherwise
    /// build a weight no forward pass accepts.
    pub fn new(
        builder: &mut Builder,
        name: &str,
        spec: impl Into<ConvSpec<D>>,
    ) -> Result<Self, ExampleError> {
        let spec = spec.into();
        let groups = spec.options.groups();

        if groups == 0
            || spec.input_channels == 0
            || spec.output_channels == 0
            || !spec.input_channels.is_multiple_of(groups)
            || !spec.output_channels.is_multiple_of(groups)
            || spec.kernel.contains(&0)
        {
            return Err(ExampleError::Check(format!(
                "convolution {name}: {} -> {} channels, kernel {:?} and {groups} groups are not a valid layer",
                spec.input_channels, spec.output_channels, spec.kernel
            )));
        }

        let per_group = spec.input_channels / groups;
        let fan_in: usize = per_group * spec.kernel.iter().product::<usize>();
        let scale = (fan_in as f32).sqrt().recip();
        let mut dims = vec![spec.output_channels, per_group];
        dims.extend(spec.kernel);
        let weight = builder.normal(&format!("{name}.weight"), (&dims, scale))?;

        let bias = if spec.bias {
            Some(builder.constant(&format!("{name}.bias"), (&[spec.output_channels], 0.0))?)
        } else {
            None
        };

        Ok(Self {
            weight,
            bias,
            options: spec.options,
        })
    }
}

impl Conv<1> {
    /// `[N, C_in, L] -> [N, C_out, L']`.
    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        input.conv1d(
            &store.value(self.weight),
            self.bias.map(|param| store.value(param)).as_ref(),
            self.options,
        )
    }
}

impl Conv<2> {
    /// `[N, C_in, H, W] -> [N, C_out, H', W']`.
    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        input.conv2d(
            &store.value(self.weight),
            self.bias.map(|param| store.value(param)).as_ref(),
            self.options,
        )
    }
}
