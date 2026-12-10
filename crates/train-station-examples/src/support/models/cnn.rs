//! The CNN model for the line-image task: channels-last `[batch, 8, 8, 1]`
//! images to `[batch, 3]` class logits.
use train_station::{ConvPadding, Tensor, TensorError};

use crate::ExampleError;
use crate::layers::Mode;
use crate::layers::conv::{Conv2d, ConvShape};
use crate::layers::linear::{Linear, LinearShape};
use crate::layers::norm::BatchNorm;
use crate::layers::pooling::{Window, max_pool2d};
use crate::store::{Builder, Parameters};
use crate::tasks::BAR_CLASSES;

const CHANNELS: usize = 16;
const POOL: Window = Window { size: 2, step: 2 };
/// `[16, 3, 3]` after the 3x3 valid convolution of an 8x8 image and the 2x2 pool.
const FLATTENED: usize = CHANNELS * 3 * 3;

/// `conv -> batch norm -> relu -> 2x2 max pool -> flatten -> linear`. The batch-norm running
/// statistics are buffers in the [`Parameters`], so `forward` takes it mutably.
pub struct Cnn {
    conv: Conv2d,
    norm: BatchNorm,
    head: Linear,
}

impl Cnn {
    pub fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let shape = ConvShape {
            input_channels: 1,
            output_channels: CHANNELS,
            kernel: 3,
            padding: ConvPadding::Valid,
        };
        let head = LinearShape {
            input: FLATTENED,
            output: BAR_CLASSES,
            bias: true,
        };

        Ok(Self {
            conv: Conv2d::new(builder, "conv", shape)?,
            norm: BatchNorm::new(builder, "norm", CHANNELS)?,
            head: Linear::new(builder, "head", head)?,
        })
    }

    /// The application selects `mode`: `Train` uses batch statistics and updates the running
    /// ones, `Inference` uses the running ones and changes nothing.
    pub fn forward(
        &self,
        store: &mut Parameters,
        (images, mode): (&Tensor, Mode),
    ) -> Result<Tensor, TensorError> {
        // A permuted view: channels-last storage read as logical NCHW, no copy.
        let nchw = images.permute(&[0, 3, 1, 2])?;
        let hidden = self.conv.forward(store, &nchw)?; // [N, 16, 6, 6]
        let hidden = self.norm.forward(store, (&hidden, mode))?.relu()?;
        let pooled = max_pool2d(&hidden, POOL)?; // [N, 16, 3, 3]
        self.head.forward(store, &pooled.flatten(1, -1)?)
    }
}
