//! Complex scan derivatives. Sums reverse the carry. Products conjugate, then use the
//! holomorphic formula from ATen `cumprod_backward` (one zero, or several).

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::execution::Value;
use crate::ops::cumsum::kernels::wide::origin;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::axis_rows::{along, reduced_axis};
use crate::ops::shared::complex::{scan_carry, scan_is_zero, scan_store};
use crate::tensor::Tensor;

pub(crate) fn reverse(seed: &Tensor, dim: i64) -> Result<Tensor, TensorError> {
    if seed.dtype().identity() == C64_DTYPE.identity() {
        reverse_width::<C64>(seed, dim)
    } else {
        reverse_width::<C128>(seed, dim)
    }
}

pub(crate) fn product(
    seed: &Tensor,
    (input, output): (&Tensor, &Tensor),
    dim: i64,
) -> Result<Tensor, TensorError> {
    if input.dtype().identity() == C64_DTYPE.identity() {
        product_width::<C64>(seed, (input, output), dim)
    } else {
        product_width::<C128>(seed, (input, output), dim)
    }
}

fn reverse_width<C: Complex>(seed: &Tensor, dim: i64) -> Result<Tensor, TensorError> {
    let axis = reduced_axis(seed.shape(), dim as isize)?;
    if seed.numel() <= 1 || axis.extent == 1 {
        return Ok(seed.clone());
    }
    let lease = Value::realize(seed.value())?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<C>(runtime, seed.shape(), seed.value().dtype())?;

    for row in 0..axis.rows {
        let source = origin(seed.layout(), axis.axis, row);
        let destination = origin(&checked.layout, axis.axis, row);
        let mut carry = C128::from_parts(0.0, 0.0);
        for index in (0..axis.extent).rev() {
            let value = read::<C>(lease.as_ptr(), source, index);
            carry += scan_carry(value);
            write(
                (checked.allocation.as_mut_ptr(), destination),
                index,
                scan_store::<C>(carry),
            );
        }
    }

    drop(lease);
    Ok(publish_checked(runtime, checked))
}

fn product_width<C: Complex>(
    seed: &Tensor,
    (input, output): (&Tensor, &Tensor),
    dim: i64,
) -> Result<Tensor, TensorError> {
    let axis = reduced_axis(input.shape(), dim as isize)?;
    if input.numel() <= 1 || axis.extent == 1 {
        return Ok(seed.clone());
    }
    let seed_lease = Value::realize(seed.value())?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<C>(runtime, input.shape(), input.value().dtype())?;

    for row in 0..axis.rows {
        let seed_at = origin(seed.layout(), axis.axis, row);
        let input_at = origin(input.layout(), axis.axis, row);
        let output_at = origin(output.layout(), axis.axis, row);
        let destination = origin(&checked.layout, axis.axis, row);
        let pointer = checked.allocation.as_mut_ptr();
        product_row(
            axis.extent,
            |index| {
                (
                    scan_carry(read::<C>(seed_lease.as_ptr(), seed_at, index)),
                    scan_carry(read::<C>(input_lease.as_ptr(), input_at, index)).conj(),
                    scan_carry(read::<C>(output_lease.as_ptr(), output_at, index)).conj(),
                )
            },
            |index, value| write((pointer, destination), index, scan_store::<C>(value)),
        );
    }

    drop(output_lease);
    drop(input_lease);
    drop(seed_lease);
    Ok(publish_checked(runtime, checked))
}

fn product_row(
    extent: usize,
    load: impl Fn(usize) -> (C128, C128, C128),
    mut store: impl FnMut(usize, C128),
) {
    let zero = C128::from_parts(0.0, 0.0);
    let one = C128::from_parts(1.0, 0.0);
    let mut first = extent;
    let mut second = extent;

    for index in 0..extent {
        if scan_is_zero(load(index).1) {
            if first == extent {
                first = index;
            } else {
                second = index;
                break;
            }
        }
    }

    let mut carry = zero;
    for index in (0..first).rev() {
        let (seed, input, output) = load(index);
        carry += seed.fused_product(output);
        store(index, carry.quotient(input));
    }
    if first == extent {
        return;
    }

    let mut suffix = one;
    let total = C128::reduce(extent, |index| {
        if index > first && index < second {
            suffix = suffix.fused_product(load(index).1);
        }
        let seed = if index >= first && index < second {
            load(index).0
        } else {
            zero
        };
        suffix.fused_product(seed)
    });
    let prefix = if first == 0 { one } else { load(first - 1).2 };
    store(first, total.fused_product(prefix));

    for index in first + 1..extent {
        store(index, zero);
    }
}

fn read<C: Complex>(pointer: *const u8, place: (usize, isize), index: usize) -> C {
    // SAFETY: the realized tensor covers this logical complex element.
    unsafe {
        pointer
            .add(along(place.0, place.1, index))
            .cast::<C>()
            .read_unaligned()
    }
}

fn write<C: Complex>(place: (*mut u8, (usize, isize)), index: usize, value: C) {
    // SAFETY: the exclusive adjoint lease covers this logical element.
    unsafe {
        place
            .0
            .add(along(place.1.0, place.1.1, index))
            .cast::<C>()
            .write_unaligned(value);
    }
}
