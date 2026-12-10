//! Window pooling for `[batch, channels, height, width]` input, built from `unfold` views and
//! a reduction. `unfold` adds a window axis without copying; windows may overlap (`step <
//! size`), and the backward pass scatter-adds, so an input element covered by several windows
//! (or chosen by several window maxima) receives the sum of their gradients. Output sizes are
//! `floor((length + 2 * border - size) / step) + 1`: a trailing partial window is dropped. Max
//! pooling can opt into PyTorch's `ceil_mode` and window dilation through [`MaxPoolOptions`] and
//! [`max_pool2d_with`]; average pooling can opt into `ceil_mode` through [`AvgPoolOptions`] and
//! [`avg_pool2d_with`] and can replace the divisor with PyTorch's `divisor_override`;
//! [`avg_pool2d`] keeps floor sizing.
//!
//! Padding is an explicit constant border ([`pad2d`]) of the same width on all four sides:
//!
//! - max pooling pads with `-inf` ([`max_pool2d_padded`]), so a border element never wins and
//!   negative activations keep their value;
//! - average pooling pads with zero and chooses the divisor ([`AverageDivisor`]): the full
//!   window area (`IncludePad`, the PyTorch `count_include_pad=True` default) or the number of
//!   real elements in each window (`ExcludePad`).
//!
//! As in PyTorch, `2 * border <= size` so no window lies wholly in the border.
use train_station::{Bool, ErrorKind, ReduceOptions, Tensor, TensorError, Unfold};

/// Window edge and distance between window starts, in elements, on both spatial axes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Window {
    pub size: usize,
    pub step: usize,
}

/// Every pooling function reads `[batch, channels, height, width]`: another rank would make
/// `unfold` or the border arithmetic address the wrong axes. As in PyTorch only the batch may
/// be empty; an empty channel or spatial axis has no window to pool.
fn check_plane_rank(input: &Tensor) -> Result<(), TensorError> {
    if input.rank() != 4 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "pooling needs a [batch, channels, height, width] input",
        ));
    }
    if input.shape()[1..].contains(&0) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "pooling needs non-empty channel and spatial axes",
        ));
    }

    Ok(())
}

/// `[N, C, H, W] -> [N, C, H', W', size, size]`, a view of every window.
pub fn windows(input: &Tensor, window: Window) -> Result<Tensor, TensorError> {
    check_plane_rank(input)?;
    input
        .unfold(Unfold::new(2, window.size, window.step))?
        .unfold(Unfold::new(3, window.size, window.step))
}

/// Maximum of each window; ties keep the first element in row-major order.
pub fn max_pool2d(input: &Tensor, window: Window) -> Result<Tensor, TensorError> {
    first_max_over_last_two_axes(&windows(input, window)?)
}

fn first_max_over_last_two_axes(input: &Tensor) -> Result<Tensor, TensorError> {
    let (rows, _) = input.max_dim(-1, false)?;
    let (values, _) = rows.max_dim(-1, false)?;
    Ok(values)
}

/// Mean of each window.
pub fn mean_pool2d(input: &Tensor, window: Window) -> Result<Tensor, TensorError> {
    windows(input, window)?.mean_dims(&ReduceOptions::new([-2isize, -1], false))
}

/// Surrounds the spatial axes with `border` rows and columns of `value`, using `full` and
/// `concatenate` (differentiable in `input`). Pad with `f32::NEG_INFINITY` before a max pool
/// so padding never wins over a negative activation.
pub fn pad2d(input: &Tensor, border: usize, value: f32) -> Result<Tensor, TensorError> {
    check_plane_rank(input)?;
    if border == 0 {
        return Ok(input.clone());
    }

    let shape = input.shape();
    let (batch, channels, height, width) = (shape[0], shape[1], shape[2], shape[3]);
    let side = Tensor::full(&[batch, channels, height, border], value)?;
    let wide = Tensor::concatenate(&[&side, input, &side], 3)?;
    let cap = Tensor::full(&[batch, channels, border, width + 2 * border], value)?;

    Tensor::concatenate(&[&cap, &wide, &cap], 2)
}

/// Every max-pool option of PyTorch's `max_pool2d` for square windows: the window, the `-inf`
/// border, the distance between the taps of a window and whether a trailing partial window is
/// kept. There is no default; `dilation: 1, ceil_mode: false` is the plain
/// [`max_pool2d_padded`] pooling.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MaxPoolOptions {
    pub window: Window,
    pub border: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
}

/// Output length of one spatial axis and the `-inf` elements needed after the real data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AxisGeometry {
    outputs: usize,
    after: usize,
}

impl MaxPoolOptions {
    fn check(&self) -> Result<(), TensorError> {
        let Window { size, step } = self.window;
        if size == 0 || step == 0 || self.dilation == 0 || 2 * self.border > size {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "pooling needs size, step and dilation above zero and a border of at most half the window",
            ));
        }
        Ok(())
    }

    fn axis(&self, length: usize) -> Result<AxisGeometry, TensorError> {
        axis_geometry(
            (self.window, self.border, self.dilation, self.ceil_mode),
            length,
        )
    }
}

/// PyTorch's output length (`pooling_output_shape`): the windows that fit the padded axis, plus
/// in ceil mode one partial window, unless it would start in the right border. The arithmetic
/// is signed and wide, so no option combination overflows.
fn axis_geometry(
    (window, border, dilation, ceil_mode): (Window, usize, usize, bool),
    length: usize,
) -> Result<AxisGeometry, TensorError> {
    let (size, step) = (window.size as i128, window.step as i128);
    let (border, length) = (border as i128, length as i128);
    let extent = dilation as i128 * (size - 1) + 1;

    let slack = length + 2 * border - extent;
    let rounding = if ceil_mode { step - 1 } else { 0 };
    let mut outputs = (slack + rounding).div_euclid(step) + 1;
    if ceil_mode && (outputs - 1) * step >= length + border {
        outputs -= 1;
    }

    if outputs < 1 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "pooling window does not fit the padded input: the output size is too small",
        ));
    }

    // A floor-mode axis may end inside the border; keep it whole and let `unfold` drop the
    // partial window.
    let required = (outputs - 1) * step + extent;
    let after = border.max(required - length - border);
    let too_large = || TensorError::new(ErrorKind::Shape, "pooling geometry exceeds usize");
    Ok(AxisGeometry {
        outputs: usize::try_from(outputs).map_err(|_| too_large())?,
        after: usize::try_from(after).map_err(|_| too_large())?,
    })
}

/// Surrounds axis `dim` with `before` leading and `after` trailing elements of `value`.
fn pad_axis(
    input: &Tensor,
    (dim, before, after): (usize, usize, usize),
    value: f32,
) -> Result<Tensor, TensorError> {
    if before == 0 && after == 0 {
        return Ok(input.clone());
    }

    let mut leading = input.shape().to_vec();
    let mut trailing = leading.clone();
    leading[dim] = before;
    trailing[dim] = after;

    Tensor::concatenate(
        &[
            &Tensor::full(&leading, value)?,
            input,
            &Tensor::full(&trailing, value)?,
        ],
        dim as isize,
    )
}

/// Max pool with every PyTorch `max_pool2d` option for square windows.
///
/// The output length is PyTorch's: `floor((length + 2 * border - dilation * (size - 1) - 1) /
/// step) + 1`, or with `ceil_mode` the ceiling, minus one when that last window would start in
/// the right border. The extra elements a ceil window reaches are `-inf`, like the border, so
/// they never win. Each window takes the taps `dilation` apart; ties keep the first tap in
/// row-major order and the gradient goes to that element. A window whose every tap is border
/// (possible with a large dilation) gives `-inf` and no gradient. A window whose real taps are all
/// `-inf` also gives `-inf`, and as in PyTorch its gradient goes to its first real tap, never to
/// a border tap.
///
/// # Errors
///
/// [`ErrorKind::Shape`] for a non-rank-4 input, a zero size, step or dilation, a border above
/// half the size, or an output length below one.
pub fn max_pool2d_with(input: &Tensor, options: &MaxPoolOptions) -> Result<Tensor, TensorError> {
    options.check()?;
    check_plane_rank(input)?;

    let shape = input.shape();
    let height = options.axis(shape[2])?;
    let width = options.axis(shape[3])?;

    let border = options.border;
    let rows = pad_axis(input, (2, border, height.after), f32::NEG_INFINITY)?;
    let padded = pad_axis(&rows, (3, border, width.after), f32::NEG_INFINITY)?;

    let Window { size, step } = options.window;
    let extent = options.dilation * (size - 1) + 1;
    let mut taps = padded
        .unfold(Unfold::new(2, extent, step))?
        .unfold(Unfold::new(3, extent, step))?;

    if options.dilation > 1 {
        // Keep every `dilation`-th element of the dilated extent: the window's actual taps.
        let offsets: Vec<i64> = (0..size)
            .map(|tap| (tap * options.dilation) as i64)
            .collect();
        let offsets = Tensor::from_slice(&offsets)?;
        taps = taps
            .index_select(-2, &offsets)?
            .index_select(-1, &offsets)?;
    }

    let pooled = first_max_over_last_two_axes(&taps)?;

    if border == 0 && height.after == 0 && width.after == 0 {
        return Ok(pooled);
    }

    let geometry = (options.window, border, options.dilation);
    route_infinite_windows(
        (input, &pooled),
        (
            first_real_taps(geometry, (shape[2], height.outputs)),
            first_real_taps(geometry, (shape[3], width.outputs)),
        ),
    )
}

/// One window position along an axis: the first tap inside the input and whether any tap is.
type FirstTap = (i64, bool);

/// For each of `outputs` windows along an axis of `length` real elements, the first tap that is
/// not border (the window's `-inf` start and tail) and whether one exists.
fn first_real_taps(
    (window, border, dilation): (Window, usize, usize),
    (length, outputs): (usize, usize),
) -> Vec<FirstTap> {
    let (size, step) = (window.size as i128, window.step as i128);
    let (border, dilation, length) = (border as i128, dilation as i128, length as i128);

    (0..outputs as i128)
        .map(|output| {
            let start = output * step - border;
            let skipped = ((-start).max(0) + dilation - 1) / dilation;
            let position = start + skipped * dilation;
            let is_real = skipped < size && position < length;

            (if is_real { position as i64 } else { 0 }, is_real)
        })
        .collect()
}

/// A window whose real taps are all `-inf` ties with its `-inf` border taps, and the reduction
/// keeps the first tap of a tie, which may be a border tap that has no input element to receive
/// the seed. PyTorch routes such a window to its first real tap, a position the geometry fixes,
/// so where the pooled value is `-inf` this takes that element instead (the value is the same).
/// A window with no real tap keeps the border `-inf` and sends its seed nowhere. Cost: gathers
/// and a select over the output size, only when the pooling has border taps.
fn route_infinite_windows(
    (input, pooled): (&Tensor, &Tensor),
    (rows, columns): (Vec<FirstTap>, Vec<FirstTap>),
) -> Result<Tensor, TensorError> {
    let index =
        |taps: &[FirstTap]| Tensor::from_iter(taps.iter().map(|&(at, _)| at), &[taps.len()]);
    let picked = input
        .index_select(2, &index(&rows)?)?
        .index_select(3, &index(&columns)?)?;

    let has_real_tap = rows.iter().flat_map(|&(_, row_real)| {
        columns
            .iter()
            .map(move |&(_, column_real)| Bool(u8::from(row_real && column_real)))
    });
    let has_real_tap = Tensor::from_iter(has_real_tap, &[1, 1, rows.len(), columns.len()])?;
    let negative_infinity = Tensor::scalar(f32::NEG_INFINITY)?;
    let picked = picked.where_cond(&has_real_tap, &negative_infinity)?;

    let is_negative_infinity = pooled.eq(&negative_infinity)?;
    picked.where_cond(&is_negative_infinity, pooled)
}

/// Which count divides a window's sum in [`avg_pool2d`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AverageDivisor {
    /// `size * size`: zero border elements count as values.
    IncludePad,
    /// The number of input (non-border) elements the window covers.
    ExcludePad,
}

fn check_border(window: Window, border: usize) -> Result<(), TensorError> {
    if window.size == 0 || window.step == 0 || 2 * border > window.size {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "pooling needs size and step above zero and a border of at most half the window",
        ));
    }
    Ok(())
}

/// Max pool of `input` surrounded by `border` rows and columns of `-inf`.
pub fn max_pool2d_padded(
    input: &Tensor,
    (window, border): (Window, usize),
) -> Result<Tensor, TensorError> {
    max_pool2d_with(
        input,
        &MaxPoolOptions {
            window,
            border,
            dilation: 1,
            ceil_mode: false,
        },
    )
}

/// Average pool of `input` surrounded by `border` rows and columns of zero, with the divisor
/// `divisor` selects. The exclude-pad divisor is the window sum of an all-ones plane padded
/// the same way, a constant `[1, 1, H', W']` Tensor broadcast over batch and channels.
pub fn avg_pool2d(
    input: &Tensor,
    (window, border): (Window, usize),
    divisor: AverageDivisor,
) -> Result<Tensor, TensorError> {
    check_border(window, border)?;
    let padded = pad2d(input, border, 0.0)?;

    match divisor {
        AverageDivisor::IncludePad => mean_pool2d(&padded, window),
        AverageDivisor::ExcludePad => {
            let shape = input.shape();
            let ones = Tensor::ones(&[1, 1, shape[2], shape[3]])?;
            let counts = windows(&pad2d(&ones, border, 0.0)?, window)?
                .sum_dims(&ReduceOptions::new([-2isize, -1], false))?;
            windows(&padded, window)?
                .sum_dims(&ReduceOptions::new([-2isize, -1], false))?
                .div(&counts)
        }
    }
}

/// Every average-pool option of PyTorch's `avg_pool2d` that this module supports, for square
/// windows: the window, the zero border, the divisor, an optional fixed divisor and whether a
/// trailing partial window is kept. There is no default; `ceil_mode: false` with no
/// `divisor_override` is plain [`avg_pool2d`] pooling.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AvgPoolOptions {
    pub window: Window,
    pub border: usize,
    pub divisor: AverageDivisor,
    /// PyTorch's `divisor_override`: when set, every window's sum is divided by this value and
    /// `divisor` is ignored. Any nonzero `i64` is accepted, including a negative one.
    pub divisor_override: Option<i64>,
    pub ceil_mode: bool,
}

/// Average pool with PyTorch's `ceil_mode`.
///
/// The output length is the one [`max_pool2d_with`] documents (without dilation). The elements
/// a ceil window reaches beyond the border are zero and never counted: `IncludePad` divides by
/// the window clipped to the input plus its border (PyTorch's `pool_size`, so a partial window
/// at the right edge divides by fewer than `size * size`), and `ExcludePad` by the number of
/// input elements the window covers. Both divisors are constant planes broadcast over batch and
/// channels, so the gradient of each element is its seed over its window's divisor. Without
/// `ceil_mode` and `divisor_override` the result is [`avg_pool2d`] bit for bit.
///
/// A `divisor_override` replaces the divisor of every window, partial windows included, and
/// takes precedence over `divisor` and `ceil_mode`'s counting: the output is the window sum
/// (border and ceil tail are zero) divided by the value converted to `f32`, as PyTorch divides
/// its single-precision sum by the `int64` value. A negative value flips the sign of the
/// output and of the gradient; the gradient of each element is its seed over the value for each
/// window that covers it.
///
/// # Errors
///
/// [`ErrorKind::Shape`] for a non-rank-4 input, a zero size or step, a border above half the
/// size, an output length below one, or a zero `divisor_override`.
pub fn avg_pool2d_with(input: &Tensor, options: &AvgPoolOptions) -> Result<Tensor, TensorError> {
    let AvgPoolOptions {
        window,
        border,
        divisor,
        divisor_override,
        ceil_mode,
    } = *options;

    check_border(window, border)?;

    if divisor_override == Some(0) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "average pooling divisor_override must not be zero",
        ));
    }

    check_plane_rank(input)?;

    if !ceil_mode && divisor_override.is_none() {
        return avg_pool2d(input, (window, border), divisor);
    }

    let shape = input.shape();
    let geometry = (window, border, 1, ceil_mode);
    let height = axis_geometry(geometry, shape[2])?;
    let width = axis_geometry(geometry, shape[3])?;

    let rows = pad_axis(input, (2, border, height.after), 0.0)?;
    let padded = pad_axis(&rows, (3, border, width.after), 0.0)?;

    if let Some(value) = divisor_override {
        // Border and ceil tail are zero, so the window sum needs no count plane.
        let value = Tensor::from_slice(&[value as f32])?;
        return windows(&padded, window)?
            .sum_dims(&ReduceOptions::new([-2isize, -1], false))?
            .div(&value);
    }

    // The divisor plane is the outer product of one 0/1 mask per axis over the padded extent.
    // The mask counts the input and, for `IncludePad`, the border, never the ceil tail.
    let include_border = divisor == AverageDivisor::IncludePad;
    let mask = |(length, geometry): (usize, AxisGeometry), dim: usize| {
        let counted = |at: usize| {
            let inside = (border..border + length).contains(&at);
            let in_border = at < border || (border + length..length + 2 * border).contains(&at);
            f32::from(inside || (include_border && in_border))
        };
        let extent = border + length + geometry.after;
        let values: Vec<f32> = (0..extent).map(counted).collect();
        let mut shape = [1, 1, 1, 1];
        shape[dim] = extent;
        Tensor::from_slice(&values)?.reshape(&shape)
    };
    let counts = mask((shape[2], height), 2)?.mul(&mask((shape[3], width), 3)?)?;

    let sum = |plane: &Tensor| -> Result<Tensor, TensorError> {
        windows(plane, window)?.sum_dims(&ReduceOptions::new([-2isize, -1], false))
    };
    sum(&padded)?.div(&sum(&counts)?)
}

/// Mean over both spatial axes: `[N, C, H, W] -> [N, C]`.
pub fn global_mean_pool2d(input: &Tensor) -> Result<Tensor, TensorError> {
    check_plane_rank(input)?;
    input.mean_dims(&ReduceOptions::new([-2isize, -1], false))
}

/// Maximum over both spatial axes: `[N, C, H, W] -> [N, C]`; ties keep the first element.
pub fn global_max_pool2d(input: &Tensor) -> Result<Tensor, TensorError> {
    check_plane_rank(input)?;
    first_max_over_last_two_axes(input)
}
