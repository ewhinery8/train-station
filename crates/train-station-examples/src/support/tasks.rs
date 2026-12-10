//! Small generated classification tasks for the `models` and `training_loop` tutorials. Every Tensor is built from
//! a [`Stream`] with public operations (comparisons, `cast`, broadcasting), so a task is
//! replayed exactly by its seed and nothing is downloaded.
use train_station::{Arange, F32_DTYPE, I64_DTYPE, IntegerRange, Tensor, TensorError};

use crate::data::Stream;

/// Number of classes of [`rings`].
pub const RING_CLASSES: usize = 2;
/// Number of classes of [`bars`]: horizontal line, vertical line, diagonal line.
pub const BAR_CLASSES: usize = 3;
/// Edge of a [`bars`] image.
pub const IMAGE_EDGE: usize = 8;

/// Two-dimensional points `[count, 2]` from a standard normal and I64 labels `[count]`:
/// class 1 when the point lies outside the unit circle (`x² + y² > 1`), else class 0. No linear
/// function of the coordinates separates the classes; a hidden layer is needed.
pub fn rings(stream: &mut Stream, count: usize) -> Result<(Tensor, Tensor), TensorError> {
    let points = stream.normal(&[count, 2], 1.0)?;
    let outside = points
        .square()?
        .sum_dims(&train_station::ReduceOptions::new([1isize], false))?
        .gt(&Tensor::scalar(1.0f32)?)?;
    Ok((points, outside.cast(&I64_DTYPE)?))
}

/// Noisy `8 x 8` one-channel images stored **channels-last** `[count, 8, 8, 1]` (height, width,
/// channel: the order an image decoder produces) and I64 labels `[count]`. Each image holds one
/// bright line (value 1) plus normal noise of standard deviation `noise`:
/// class 0 a horizontal line at a random row, class 1 a vertical line at a random column, class 2
/// a diagonal `row - column = shift` with `shift` in `-2..=2`.
pub fn bars(
    stream: &mut Stream,
    (count, noise): (usize, f32),
) -> Result<(Tensor, Tensor), TensorError> {
    let edge = IMAGE_EDGE as i64;
    let draw = |stream: &mut Stream, low: i64, high: i64| -> Result<Tensor, TensorError> {
        stream
            .integers(&[count], IntegerRange::new(low, high))?
            .reshape(&[count, 1, 1, 1])
    };

    let kinds = stream.integers(&[count], IntegerRange::new(0, BAR_CLASSES as i64))?;
    let kind = kinds.reshape(&[count, 1, 1, 1])?;

    let row = draw(stream, 0, edge)?;
    let column = draw(stream, 0, edge)?;
    let shift = draw(stream, -2, 3)?;

    let axis = Tensor::arange(Arange::new(0i64, edge, 1))?;
    let heights = axis.reshape(&[1, IMAGE_EDGE, 1, 1])?;
    let widths = axis.reshape(&[1, 1, IMAGE_EDGE, 1])?;

    let flag = |class: i64| -> Result<Tensor, TensorError> {
        kind.eq(&Tensor::scalar(class)?)?.cast(&F32_DTYPE)
    };
    let horizontal = heights.eq(&row)?.cast(&F32_DTYPE)?;
    let vertical = widths.eq(&column)?.cast(&F32_DTYPE)?;
    let diagonal = heights.sub(&widths)?.eq(&shift)?.cast(&F32_DTYPE)?;

    let lines = flag(0)?
        .mul(&horizontal)?
        .add(&flag(1)?.mul(&vertical)?)?
        .add(&flag(2)?.mul(&diagonal)?)?;

    let noise = stream.normal(&[count, IMAGE_EDGE, IMAGE_EDGE, 1], noise)?;
    Ok((lines.add(&noise)?, kinds))
}

/// Number of classes of [`signals`].
pub const SIGNAL_CLASSES: usize = 2;
/// Standard deviation of the noise channel of [`signals`].
pub const SIGNAL_NOISE: f32 = 0.5;

/// Delayed recall. Float sequences `[count, steps, 2]` and I64 labels `[count]`: the label is
/// drawn first; channel 0 holds `+1` (label 1) or `-1` (label 0) at step 0 and exactly zero at
/// every later step, channel 1 is normal noise of standard deviation [`SIGNAL_NOISE`] at every
/// step. Only step 0 carries the label, so a recurrent state must keep it for `steps - 1` more
/// steps, and a gradient that is cut earlier cannot teach the parameters to do so.
pub fn signals(
    stream: &mut Stream,
    (count, steps): (usize, usize),
) -> Result<(Tensor, Tensor), TensorError> {
    let labels = stream.integers(&[count], IntegerRange::new(0, SIGNAL_CLASSES as i64))?;

    let sign = labels
        .cast(&F32_DTYPE)?
        .mul(&Tensor::scalar(2.0f32)?)?
        .sub(&Tensor::scalar(1.0f32)?)?
        .reshape(&[count, 1, 1])?;

    let first = Tensor::arange(Arange::new(0i64, steps as i64, 1))?
        .eq(&Tensor::scalar(0i64)?)?
        .cast(&F32_DTYPE)?
        .reshape(&[1, steps, 1])?;

    let signal = sign.mul(&first)?;
    let noise = stream.normal(&[count, steps, 1], SIGNAL_NOISE)?;
    Ok((Tensor::concatenate(&[&signal, &noise], 2)?, labels))
}

/// Period of the token sequences of [`repeats`].
pub const REPEAT_PERIOD: usize = 3;
/// Number of input positions of [`repeats`].
pub const REPEAT_CONTEXT: usize = 8;

/// Repeating token sequences. A random block of [`REPEAT_PERIOD`] tokens from `0..vocabulary` is
/// repeated three times, giving nine tokens; the inputs are the first eight, `[count, 8]`, and the
/// targets the last eight (the same sequence shifted by one), both I64. From input position
/// `2` on, the next token equals the input two positions earlier, so predicting it needs
/// position-aware attention; positions `0` and `1` predict random tokens and carry no signal.
pub fn repeats(
    stream: &mut Stream,
    (count, vocabulary): (usize, usize),
) -> Result<(Tensor, Tensor), TensorError> {
    let block = stream.integers(
        &[count, REPEAT_PERIOD],
        IntegerRange::new(0, vocabulary as i64),
    )?;
    let sequence = Tensor::concatenate(&[&block, &block, &block], 1)?;
    let inputs = sequence.narrow(1, 0, REPEAT_CONTEXT)?;
    let targets = sequence.narrow(1, 1, REPEAT_CONTEXT)?;
    Ok((inputs.contiguous()?, targets.contiguous()?))
}
