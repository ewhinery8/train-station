//! Product VJP from zero counts. `product / input` is used only when a row has no zero.

use crate::error::TensorError;
use crate::execution::Value;
use crate::layout::Layout;
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{checkout_f32, checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::lane_ops::canonical_mul;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::logical_index;
use crate::ops::shared::simd::Isa;
use crate::tensor::Tensor;

use super::tree::product_loaded;
pub(super) mod complex_backward;
pub(super) mod vjp_lanes;

pub(super) fn product_vjp(
    cotangent: &Tensor,
    input: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    if crate::ops::shared::complex::dtype(input.dtype().identity()).is_some() {
        return self::complex_backward::vjp(cotangent, input, options);
    }

    let widened = crate::ops::shared::half_reduce::widened_seed(cotangent)?;
    let cotangent = widened.as_ref().unwrap_or(cotangent);
    if input.dtype().identity() == crate::dtype::F16_DTYPE.identity() {
        return product_of::<crate::dtype::F16>(cotangent, input, options);
    }
    if input.dtype().identity() == crate::dtype::BF16_DTYPE.identity() {
        return product_of::<crate::dtype::Bf16>(cotangent, input, options);
    }

    product_of::<f32>(cotangent, input, options)
}

fn product_of<H: crate::dtype::F32Storage>(
    cotangent: &Tensor,
    input: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(input.shape(), options)?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<H>(runtime, input.shape(), input.value().dtype())?;
    let count = checked.layout.numel();
    let destination = checked.allocation.as_mut_ptr().cast::<H>();

    if size_of::<H>() == size_of::<f32>() {
        // SAFETY: the legacy F32 sparse-zero row body needs initialized quiet lanes.
        unsafe {
            destination.write_bytes(0, count);
        }
    }

    if plan.output_count() == 0 || plan.reduced_extent() == 0 || count == 0 {
        return Ok(publish_checked(runtime, checked));
    }

    let input_lease = Value::realize(input.value())?;
    let grad_lease = Value::realize(cotangent.value())?;
    let extent = plan.reduced_extent();
    let isa = preferred_isa(runtime);
    let mut coords = vec![0usize; input.layout().rank()];
    let mut prefix = None;

    for row in 0..plan.output_count() {
        let scale = read_at((grad_lease.as_ptr(), cotangent.layout()), row);
        let mut zeros = 0usize;
        for step in 0..extent {
            if read_reduced::<H>((input_lease.as_ptr(), input.layout(), &plan), (row, step)) == 0.0
            {
                zeros += 1;
            }
        }

        let row = Scatter {
            plan: &plan,
            input: input.layout(),
            source: input_lease.as_ptr(),
            destination,
            row,
            extent,
            scale,
            isa,
        };

        if zeros > 1 && options.dims.is_empty() {
            // SAFETY: a full reduction has one row; its multiple-zero derivative is literal +0
            // whatever the seed (ATen `prod_backward` returns `zeros_like`).
            unsafe {
                destination.write_bytes(0, count);
            }
        } else if zeros > 0 {
            let scratch = match &mut prefix {
                Some(scratch) => scratch,
                slot @ None => {
                    slot.insert(checkout_f32(runtime, &[extent], cotangent.value().dtype())?)
                }
            };

            scatter_zero_row(row, &mut coords, scratch.allocation.as_mut_ptr().cast());
        } else {
            scatter_row(row, &mut coords);
        }
    }

    drop(grad_lease);
    drop(input_lease);
    Ok(publish_checked(runtime, checked))
}

struct Scatter<'a, H> {
    plan: &'a Reduction,
    input: &'a Layout,
    source: *const u8,
    destination: *mut H,
    row: usize,
    extent: usize,
    scale: f32,
    isa: Option<Isa>,
}

/// A row without a zero: `scale * (product / x)`.
fn scatter_row<H: crate::dtype::F32Storage>(row: Scatter<'_, H>, coords: &mut [usize]) {
    let read = |step| read_reduced::<H>((row.source, row.input, row.plan), (row.row, step));
    let product = product_loaded(row.extent, (1, 0), read);

    if row.plan.packed_suffix(row.input) {
        let bytes = row.plan.element_offset(row.input, (row.row, 0));
        let base = logical_index(
            row.input.shape(),
            row.plan.reduced(),
            row.plan.kept(),
            row.row,
            0,
        );
        // SAFETY: `bytes` is the first element of this packed input row, and `base`
        // is its exclusive index in the fresh contiguous gradient.
        let written = unsafe {
            self::vjp_lanes::scale_row(
                row.source.add(bytes).cast::<H>(),
                row.destination.add(base),
                row.extent,
                product,
                row.scale,
                row.isa,
            )
        };
        if written {
            return;
        }
    }

    for step in 0..row.extent {
        // The packed lanes' NaN repair (`vjp_lanes`): the multiply's canonical NaN.
        let gradient = canonical_mul(row.scale, product / read(step));
        write_logical(&row, (step, gradient), coords);
    }
}

/// A row with a zero: ATen's `prod_safe_zeros_backward`. Exclusive products keep the native F32
/// scan's widened accumulator and F32 saves, so a lane without the lone zero is `seed * 0` (a signed
/// zero, or NaN for a nonfinite seed) and a NaN or infinity elsewhere reaches every lane. Only rows
/// containing zeros need the one reusable checked prefix buffer.
fn scatter_zero_row<H: crate::dtype::F32Storage>(
    row: Scatter<'_, H>,
    coords: &mut [usize],
    prefix: *mut f32,
) {
    let mut accumulated = 1.0f64;
    for step in 0..row.extent {
        // SAFETY: the checked F32 scratch covers extent slots, all written before the reverse pass.
        unsafe {
            prefix.add(step).write(accumulated as f32);
        }
        accumulated *= f64::from(read_reduced::<H>(
            (row.source, row.input, row.plan),
            (row.row, step),
        ));
    }

    accumulated = 1.0;
    for step in (0..row.extent).rev() {
        // SAFETY: the forward pass initialized this in-range scratch slot.
        let left = unsafe { prefix.add(step).read() };
        let slope = left * accumulated as f32;
        write_logical(&row, (step, row.scale * slope), coords);
        accumulated *= f64::from(read_reduced::<H>(
            (row.source, row.input, row.plan),
            (row.row, step),
        ));
    }
}

fn read_reduced<H: crate::dtype::F32Storage>(
    source: (*const u8, &Layout, &Reduction),
    index: (usize, usize),
) -> f32 {
    let (pointer, layout, plan) = source;
    let offset = plan.element_offset(layout, index);

    // SAFETY: `offset` is a logical element of the realized input.
    unsafe { pointer.add(offset).cast::<H>().read_unaligned() }.expand()
}

fn read_at(source: (*const u8, &Layout), index: usize) -> f32 {
    let (pointer, layout) = source;
    let offset = logical_offset(layout, index);

    // SAFETY: `index` is inside the realized tensor.
    unsafe { pointer.add(offset).cast::<f32>().read() }
}

fn write_logical<H: crate::dtype::F32Storage>(
    row: &Scatter<'_, H>,
    write: (usize, f32),
    coords: &mut [usize],
) {
    let (step, value) = write;
    let shape = row.input.shape();
    coords[..shape.len()].fill(0);
    decode(step, row.plan.reduced(), (shape, coords));
    decode(row.row, row.plan.kept(), (shape, coords));

    let mut linear = 0usize;
    for (axis, dim) in shape.iter().copied().enumerate() {
        linear = linear.saturating_mul(dim).saturating_add(coords[axis]);
    }

    // SAFETY: `linear` is the row-major index of the fresh contiguous gradient.
    unsafe { row.destination.add(linear).write(H::compress(value)) };
}

fn decode(index: usize, axes: &[usize], into: (&[usize], &mut [usize])) {
    let (shape, coords) = into;
    let mut rest = index;
    for &axis in axes.iter().rev() {
        let dim = shape[axis];
        coords[axis] = if dim == 0 { 0 } else { rest % dim };
        rest /= dim.max(1);
    }
}
