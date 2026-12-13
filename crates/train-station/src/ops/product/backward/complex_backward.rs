//! Conjugated complex product VJP; zero rows use exclusive widened prefix/suffix scans.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::execution::Value;
use crate::layout::Layout;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::tensor::Tensor;

pub(in crate::ops::product) fn vjp(
    cotangent: &Tensor,
    input: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    if input.dtype().identity() == C64_DTYPE.identity() {
        product_of::<C64>(cotangent, input, options)
    } else {
        product_of::<C128>(cotangent, input, options)
    }
}

fn product_of<C: Complex>(
    cotangent: &Tensor,
    input: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(input.shape(), options)?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<C>(runtime, input.shape(), input.value().dtype())?;

    if checked.layout.numel() == 0 {
        return Ok(publish_checked(runtime, checked));
    }

    let input_lease = Value::realize(input.value())?;
    let grad_lease = Value::realize(cotangent.value())?;
    let source = Source {
        pointer: input_lease.as_ptr(),
        layout: input.layout(),
        plan: &plan,
    };

    let destination = checked.allocation.as_mut_ptr();
    let extent = plan.reduced_extent();

    // ATen's dim overload takes the exclusive-scan branch for every row if any row has a zero.
    let has_zero = (0..input.layout().numel()).any(|index| {
        let offset = logical_offset(input.layout(), index);
        // SAFETY: the logical index addresses an initialized native complex element.
        (unsafe {
            input_lease
                .as_ptr()
                .add(offset)
                .cast::<C>()
                .read_unaligned()
        }) == C::ZERO
    });

    let mut prefix = None;
    for row in 0..plan.output_count() {
        let offset = logical_offset(cotangent.layout(), row);
        // SAFETY: row indexes the validated cotangent shape and dtype.
        let seed = unsafe { grad_lease.as_ptr().add(offset).cast::<C>().read_unaligned() };

        let write = |step, value| {
            let offset = plan.element_offset(&checked.layout, (row, step));
            // SAFETY: every reduction coordinate maps uniquely to the fresh dense gradient.
            unsafe { destination.add(offset).cast::<C>().write(value) };
        };

        if input.rank() == 0 || (extent == 1 && has_zero) {
            write(0, seed);
            continue;
        }

        let zeros = if options.dims().is_empty() && has_zero {
            (0..extent)
                .filter(|&step| source.load::<C>((row, step)) == C::ZERO)
                .count()
        } else {
            0
        };

        if zeros > 1 {
            for step in 0..extent {
                write(step, C::ZERO);
            }
        } else if has_zero {
            let scratch = match &mut prefix {
                Some(scratch) => scratch,
                slot @ None => slot.insert(checkout_for::<C>(
                    runtime,
                    &[extent],
                    input.value().dtype(),
                )?),
            };

            let prefix = scratch.allocation.as_mut_ptr().cast::<C>();
            let mut accumulated = C128::new(1.0, 0.0);
            for step in 0..extent {
                // SAFETY: scratch covers the entire row; the reverse pass reads after initialization.
                unsafe {
                    prefix
                        .add(step)
                        .write(C::from_parts(accumulated.re, accumulated.im))
                };
                accumulated *= widen(source.load::<C>((row, step)));
            }

            accumulated = C128::new(1.0, 0.0);
            for step in (0..extent).rev() {
                let suffix = C::from_parts(accumulated.re, accumulated.im);
                // SAFETY: the forward pass initialized every in-range scratch element.
                let left = unsafe { prefix.add(step).read() };
                write(step, seed * (left * suffix).conj());
                accumulated *= widen(source.load::<C>((row, step)));
            }
        } else {
            let total =
                crate::ops::product::kernels::complex::product_loaded::<C>(extent, |step| {
                    source.load((row, step))
                });

            for step in 0..extent {
                let slope = total.quotient(source.load((row, step))).conj();
                write(step, seed * slope);
            }
        }
    }

    Ok(publish_checked(runtime, checked))
}

struct Source<'a> {
    pointer: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
}

impl Source<'_> {
    #[inline]
    fn load<C: Complex>(&self, index: (usize, usize)) -> C {
        let offset = self.plan.element_offset(self.layout, index);
        // SAFETY: the normalized reduction coordinate addresses initialized native C storage.
        unsafe { self.pointer.add(offset).cast::<C>().read_unaligned() }
    }
}

#[inline]
fn widen<C: Complex>(value: C) -> C128 {
    let (real, imaginary) = value.parts();
    C128::new(real, imaginary)
}
