//! The `cnn_sgd` workload: two convolutions, max and average pooling with explicit borders,
//! a global mean and an affine head on mean squared error, trained with SGD with momentum.
//!
//! `x -> conv1 -> tanh -> max pool (border of -inf) -> conv2 -> gelu [+ residual] -> average pool
//! (border of zero, include or exclude pad) -> global mean -> affine -> mse`. Tanh sits before the max pool
//! so no window of equal values (as after a ReLU) makes the argmax a tie.
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_examples::optimizers::SgdSettings;

use crate::ValidationError;
use crate::ml_workload::layout::{Builder, ELEMENTWISE_STAGES, Group};
use crate::ml_workload::spec::{
    Cursor, DROP_AVG_CEIL, DROP_DIVISOR_OVERRIDE, DROP_MAX_CEIL, DROP_MAX_DILATION, ElementType,
    InputSpec, NESTEROV, RESIDUAL, ZERO_PAD_MAX, push_f32,
};

/// One convolution layer: square kernel, stride, symmetric zero padding, dilation, groups.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvLayer {
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

/// A pooling window: square `size`, `step`, and a `border` of padding on all four sides.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PoolLayer {
    pub size: usize,
    pub step: usize,
    pub border: usize,
}

/// A pooling option the reference silently drops (a planted fault; the candidate refuses it).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DroppedPoolingOption {
    MaxCeilMode,
    MaxDilation,
    AverageCeilMode,
    DivisorOverride,
}

impl DroppedPoolingOption {
    const ALL: [(Self, u32); 4] = [
        (Self::MaxCeilMode, DROP_MAX_CEIL),
        (Self::MaxDilation, DROP_MAX_DILATION),
        (Self::AverageCeilMode, DROP_AVG_CEIL),
        (Self::DivisorOverride, DROP_DIVISOR_OVERRIDE),
    ];

    fn flag(self) -> u32 {
        Self::ALL
            .iter()
            .find_map(|&(option, flag)| (option == self).then_some(flag))
            .unwrap_or(0)
    }

    /// The option a flag word drops; more than one dropped option is malformed.
    fn from_flags(flags: u32) -> Result<Option<Self>, ValidationError> {
        let mut dropped = Self::ALL
            .iter()
            .filter(|&&(_, flag)| flags & flag != 0)
            .map(|&(option, _)| option);
        let first = dropped.next();

        if dropped.next().is_some() {
            return Err(ValidationError::setup(
                "at most one pooling option may be dropped",
            ));
        }

        Ok(first)
    }
}

/// One convolution workload: two convolutions with max and average pooling.
#[derive(Clone, Debug, PartialEq)]
pub struct CnnSpec {
    pub batch: usize,
    pub input_channels: usize,
    pub height: usize,
    pub width: usize,
    pub conv1: ConvLayer,
    pub max_pool: PoolLayer,
    pub conv2: ConvLayer,
    pub avg_pool: PoolLayer,
    pub divisor: AverageDivisor,
    /// Distance between the taps of a max pool window (`1` is a contiguous window).
    pub max_dilation: usize,
    /// PyTorch `ceil_mode` of the max pool: a trailing partial window is kept.
    pub max_ceil_mode: bool,
    /// PyTorch `ceil_mode` of the average pool.
    pub avg_ceil_mode: bool,
    /// PyTorch `divisor_override` of the average pool: a nonzero fixed divisor for every window.
    pub divisor_override: Option<i64>,
    /// The second block adds its input back: `gelu(conv2(pooled)) + pooled` (needs a
    /// shape-preserving second convolution).
    pub residual: bool,
    /// Reference only: the max pool border is zero instead of `-inf`.
    pub zero_padded_max: bool,
    /// Reference only: the native recipe ignores this pooling option.
    pub dropped_pooling_option: Option<DroppedPoolingOption>,
    pub outputs: usize,
    pub settings: SgdSettings,
}

/// Spatial extents after each stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Geometry {
    pub conv1: [usize; 2],
    pub pooled: [usize; 2],
    pub conv2: [usize; 2],
    pub averaged: [usize; 2],
}

impl ConvLayer {
    fn length(self, length: usize) -> Option<usize> {
        let reach = self.dilation * self.kernel.checked_sub(1)? + 1;
        let span = (length + 2 * self.padding).checked_sub(reach)?;
        Some(span / self.stride + 1)
    }

    fn words(self) -> [u32; 6] {
        [
            self.out_channels as u32,
            self.kernel as u32,
            self.stride as u32,
            self.padding as u32,
            self.dilation as u32,
            self.groups as u32,
        ]
    }

    fn read(cursor: &mut Cursor<'_>) -> Result<Self, ValidationError> {
        Ok(Self {
            out_channels: cursor.count()?,
            kernel: cursor.count()?,
            stride: cursor.count()?,
            padding: cursor.count()?,
            dilation: cursor.count()?,
            groups: cursor.count()?,
        })
    }

    fn valid(self, input_channels: usize) -> bool {
        self.out_channels > 0
            && self.kernel > 0
            && self.stride > 0
            && self.dilation > 0
            && self.groups > 0
            && input_channels.is_multiple_of(self.groups)
            && self.out_channels.is_multiple_of(self.groups)
    }
}

impl PoolLayer {
    /// PyTorch's `pooling_output_shape` for one axis: the windows that fit the padded axis, plus
    /// in ceil mode one partial window unless it would start in the right border.
    fn length(self, (dilation, ceil_mode): (usize, bool), length: usize) -> Option<usize> {
        let extent = dilation * (self.size - 1) + 1;
        let span = (length + 2 * self.border).checked_sub(extent)?;
        let rounding = if ceil_mode { self.step - 1 } else { 0 };
        let outputs = (span + rounding) / self.step + 1;
        let starts_in_border = (outputs - 1) * self.step >= length + self.border;
        Some(outputs - usize::from(ceil_mode && starts_in_border))
    }

    fn valid(self) -> bool {
        self.size > 0 && self.step > 0 && 2 * self.border <= self.size
    }
}

/// A word that is `0` or `1`.
fn flag_word(cursor: &mut Cursor<'_>) -> Result<bool, ValidationError> {
    match cursor.word()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(ValidationError::setup(
            "a pooling option switch is neither 0 nor 1",
        )),
    }
}

fn pair(height: usize, width: usize, stage: impl Fn(usize) -> Option<usize>) -> Option<[usize; 2]> {
    Some([stage(height)?, stage(width)?])
}

impl CnnSpec {
    /// The extents of every stage, or `None` when a window does not fit.
    pub(super) fn geometry(&self) -> Option<Geometry> {
        let valid = self.conv1.valid(self.input_channels)
            && self.conv2.valid(self.conv1.out_channels)
            && self.max_pool.valid()
            && self.avg_pool.valid()
            && self.max_dilation > 0
            && self.divisor_override != Some(0);

        if !valid || self.batch == 0 || self.outputs == 0 || self.input_channels == 0 {
            return None;
        }

        let conv1 = pair(self.height, self.width, |length| self.conv1.length(length))?;
        let max_options = (self.max_dilation, self.max_ceil_mode);
        let pooled = pair(conv1[0], conv1[1], |length| {
            self.max_pool.length(max_options, length)
        })?;
        let conv2 = pair(pooled[0], pooled[1], |length| self.conv2.length(length))?;
        let averaged = pair(conv2[0], conv2[1], |length| {
            self.avg_pool.length((1, self.avg_ceil_mode), length)
        })?;
        let preserving = conv2 == pooled && self.conv2.out_channels == self.conv1.out_channels;

        if self.residual && !preserving {
            return None;
        }

        Some(Geometry {
            conv1,
            pooled,
            conv2,
            averaged,
        })
    }

    /// The attribute words: the revision 2 tail followed by the six pooling option words
    /// (max dilation, max and average `ceil_mode`, whether `divisor_override` is set and its
    /// `i64` as low and high words).
    pub(super) fn words(&self) -> Result<(u32, u32, u32, Vec<u32>), ValidationError> {
        let flags = (NESTEROV * u32::from(self.settings.nesterov))
            | (RESIDUAL * u32::from(self.residual))
            | (ZERO_PAD_MAX * u32::from(self.zero_padded_max))
            | self
                .dropped_pooling_option
                .map_or(0, DroppedPoolingOption::flag);

        let mut tail = vec![
            self.batch as u32,
            self.input_channels as u32,
            self.height as u32,
            self.width as u32,
        ];
        tail.extend(self.conv1.words());
        tail.extend([
            self.max_pool.size as u32,
            self.max_pool.step as u32,
            self.max_pool.border as u32,
        ]);
        tail.extend(self.conv2.words());
        tail.extend([
            self.avg_pool.size as u32,
            self.avg_pool.step as u32,
            self.avg_pool.border as u32,
            u32::from(self.divisor == AverageDivisor::ExcludePad),
            self.outputs as u32,
        ]);
        push_f32(
            &mut tail,
            &[self.settings.learning_rate, self.settings.momentum],
        );
        let override_bits = self.divisor_override.unwrap_or(0) as u64;
        tail.extend([
            self.max_dilation as u32,
            u32::from(self.max_ceil_mode),
            u32::from(self.avg_ceil_mode),
            u32::from(self.divisor_override.is_some()),
            override_bits as u32,
            (override_bits >> 32) as u32,
        ]);

        Ok((
            super::spec::KIND_CNN,
            super::spec::OPTIMIZER_SGD,
            flags,
            tail,
        ))
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let dropped = DROP_MAX_CEIL | DROP_MAX_DILATION | DROP_AVG_CEIL | DROP_DIVISOR_OVERRIDE;
        if flags & !(NESTEROV | RESIDUAL | ZERO_PAD_MAX | dropped) != 0 {
            return Err(ValidationError::setup(
                "flag does not belong to the CNN workload",
            ));
        }

        let dropped_pooling_option = DroppedPoolingOption::from_flags(flags)?;
        let (batch, input_channels, height, width) = (
            cursor.count()?,
            cursor.count()?,
            cursor.count()?,
            cursor.count()?,
        );
        let conv1 = ConvLayer::read(cursor)?;
        let max_pool = PoolLayer {
            size: cursor.count()?,
            step: cursor.count()?,
            border: cursor.count()?,
        };
        let conv2 = ConvLayer::read(cursor)?;
        let avg_pool = PoolLayer {
            size: cursor.count()?,
            step: cursor.count()?,
            border: cursor.count()?,
        };
        let divisor = match cursor.word()? {
            0 => AverageDivisor::IncludePad,
            1 => AverageDivisor::ExcludePad,
            _ => return Err(ValidationError::setup("unknown average pooling divisor")),
        };
        let outputs = cursor.count()?;
        let settings = SgdSettings {
            learning_rate: cursor.real()?,
            momentum: cursor.real()?,
            nesterov: flags & NESTEROV != 0,
        };
        let max_dilation = cursor.count()?;
        let (max_ceil_mode, avg_ceil_mode) = (flag_word(cursor)?, flag_word(cursor)?);
        let present = flag_word(cursor)?;
        let override_bits = u64::from(cursor.word()?) | (u64::from(cursor.word()?) << 32);

        if !present && override_bits != 0 {
            return Err(ValidationError::setup(
                "an absent divisor override carries a value",
            ));
        }

        let spec = Self {
            batch,
            input_channels,
            height,
            width,
            conv1,
            max_pool,
            conv2,
            avg_pool,
            divisor,
            max_dilation,
            max_ceil_mode,
            avg_ceil_mode,
            divisor_override: present.then_some(override_bits as i64),
            residual: flags & RESIDUAL != 0,
            zero_padded_max: flags & ZERO_PAD_MAX != 0,
            dropped_pooling_option,
            outputs,
            settings,
        };

        if spec.geometry().is_none() {
            return Err(ValidationError::setup(
                "the CNN workload geometry is not a valid network",
            ));
        }

        Ok(spec)
    }

    /// Name and shape of every parameter, in `Parameters::entries` order.
    pub fn parameter_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let (c1, c2) = (self.conv1, self.conv2);
        vec![
            (
                "conv1.weight".to_owned(),
                vec![
                    c1.out_channels,
                    self.input_channels / c1.groups,
                    c1.kernel,
                    c1.kernel,
                ],
            ),
            ("conv1.bias".to_owned(), vec![c1.out_channels]),
            (
                "conv2.weight".to_owned(),
                vec![
                    c2.out_channels,
                    c1.out_channels / c2.groups,
                    c2.kernel,
                    c2.kernel,
                ],
            ),
            ("conv2.bias".to_owned(), vec![c2.out_channels]),
            (
                "head.weight".to_owned(),
                vec![self.outputs, c2.out_channels],
            ),
            ("head.bias".to_owned(), vec![self.outputs]),
        ]
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let f32_input = |shape: Vec<usize>| InputSpec {
            element: ElementType::F32,
            shape,
        };
        let mut inputs: Vec<InputSpec> = self
            .parameter_shapes()
            .into_iter()
            .map(|(_, shape)| f32_input(shape))
            .collect();

        for _ in 0..steps {
            inputs.push(f32_input(vec![
                self.batch,
                self.input_channels,
                self.height,
                self.width,
            ]));
            inputs.push(f32_input(vec![self.batch, self.outputs]));
        }

        inputs
    }

    /// Sum of the contraction and reduction lengths along the longest forward path, and the
    /// number of values the weight gradients reduce over (batch times spatial positions).
    fn chain(&self, geometry: Geometry) -> (u64, u64) {
        let kernel = |layer: ConvLayer, channels: usize| {
            (channels / layer.groups * layer.kernel * layer.kernel) as u64
        };
        let area = |extent: [usize; 2]| (extent[0] * extent[1]) as u64;

        let forward = kernel(self.conv1, self.input_channels)
            + kernel(self.conv2, self.conv1.out_channels)
            + (self.avg_pool.size * self.avg_pool.size) as u64
            + area(geometry.averaged)
            + self.conv2.out_channels as u64;
        let batch = self.batch as u64;
        let weights = [
            batch * area(geometry.conv1),
            batch * area(geometry.conv2),
            batch,
        ];

        (forward, weights.into_iter().max().unwrap_or(0))
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        let Some(geometry) = self.geometry() else {
            return;
        };

        let (forward, weights) = self.chain(geometry);
        let batch = self.batch;
        let first = (self.input_channels / self.conv1.groups * self.conv1.kernel.pow(2)) as u64;
        let both =
            first + (self.conv1.out_channels / self.conv2.groups * self.conv2.kernel.pow(2)) as u64;
        let stages = ELEMENTWISE_STAGES;
        let gradient = 2 * forward + weights + stages;
        let shapes = self.parameter_shapes();
        let numel = |shape: &[usize]| shape.iter().product::<usize>();
        let length = |extent: [usize; 2], channels: usize| batch * channels * extent[0] * extent[1];

        builder.push(
            ("loss", Group::Loss),
            (1, forward + (batch * self.outputs) as u64 + stages),
        );
        builder.push(("flags", Group::Flags), (shapes.len(), 0));

        for (name, shape) in &shapes {
            builder.push((name, Group::Gradient), (numel(shape), gradient));
        }

        builder.push(
            ("output", Group::Output),
            (batch * self.outputs, forward + stages),
        );
        builder.push(
            ("pool_max", Group::Activation),
            (
                length(geometry.pooled, self.conv1.out_channels),
                first + stages,
            ),
        );

        let averaged = both + (self.avg_pool.size * self.avg_pool.size) as u64;
        builder.push(
            ("pool_avg", Group::Activation),
            (
                length(geometry.averaged, self.conv2.out_channels),
                averaged + stages,
            ),
        );
        builder.push(
            ("features", Group::Activation),
            (
                batch * self.conv2.out_channels,
                averaged + (geometry.averaged[0] * geometry.averaged[1]) as u64 + stages,
            ),
        );
        builder.push(
            ("input", Group::InputGradient),
            (
                batch * self.input_channels * self.height * self.width,
                2 * forward + stages,
            ),
        );

        for group in [Group::Parameter, Group::Velocity] {
            for (name, shape) in &shapes {
                builder.push((name, group), (numel(shape), gradient));
            }
        }
    }
}
