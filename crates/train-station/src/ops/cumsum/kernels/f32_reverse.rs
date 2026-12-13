//! Reverse F32 scans. Each SIMD lane owns one row and keeps an F64 carry.
//!
//! `ops::shared::scan` re-exports the two entries so existing VJP callers stay put.
//!
//! A single row stays on the scalar chain. Cumprod uses the lane formula only when
//! every row in the group has no zero; a zero row keeps the scalar prefix/suffix split.

use crate::error::TensorError;
use crate::execution::Value;
use crate::ops::shared::adjoint::schedule::{checkout_f32, publish_checked};
use crate::ops::shared::axis_rows::{along, read_f32, reduced_axis, row_origin, write_f32};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneOps;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// Reverse accumulation of `seed` along `dim`. Cumulative-sum VJP.
pub(crate) fn reverse_cumsum(seed: &Tensor, dim: i64) -> Result<Tensor, TensorError> {
    let lease = Value::realize(seed.value())?;
    let axis = reduced_axis(seed.shape(), dim as isize)?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_f32(runtime, seed.shape(), seed.value().dtype())?;

    if axis.rows > 0 && axis.extent > 0 {
        launch_sum(
            runtime,
            &SumRows {
                source: lease.as_ptr(),
                destination: checked.allocation.as_mut_ptr(),
                shape: seed.shape(),
                source_strides: seed.layout().byte_strides(),
                source_base: seed.layout().byte_offset(),
                out_strides: checked.layout.byte_strides(),
                axis: axis.axis,
                extent: axis.extent,
                rows: axis.rows,
            },
        );
    }

    drop(lease);
    Ok(publish_checked(runtime, checked))
}

struct SumRows<'a> {
    source: *const u8,
    destination: *mut u8,
    shape: &'a [usize],
    source_strides: &'a [isize],
    source_base: usize,
    out_strides: &'a [isize],
    axis: usize,
    extent: usize,
    rows: usize,
}

fn launch_sum(runtime: &Runtime, data: &SumRows<'_>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = f64_isa(runtime, data.rows) {
        // SAFETY: `f64_isa` returns only an ISA present in the runtime mask.
        unsafe {
            match isa {
                Isa::Sse => sum_sse(data),
                Isa::Avx2 => sum_avx2(data),
                Isa::Avx512 => sum_avx512(data),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = runtime;
    for row in 0..data.rows {
        reverse_row(data, row);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn f64_isa(runtime: &Runtime, rows: usize) -> Option<Isa> {
    let features = runtime.cpu_features();
    [Isa::Avx2, Isa::Avx512, Isa::Sse].into_iter().find(|isa| {
        let width = isa.width() / 2;
        width > 1 && rows >= width && features.contains_isa(*isa)
    })
}

macro_rules! sum_isa {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// The named target feature is available and `data` covers its rows.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(data: &SumRows<'_>) {
            use crate::ops::shared::lanes::$lanes;
            sum_rows::<$lanes>(data);
        }
    };
}

sum_isa!(sum_sse, "sse2", F64x2);
sum_isa!(sum_avx2, "avx2", F64x4);
sum_isa!(sum_avx512, "avx512f", F64x8);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sum_rows<L: LaneOps<Elem = f64>>(data: &SumRows<'_>) {
    let source_stride = data.source_strides.get(data.axis).copied().unwrap_or(0);
    let destination_stride = data.out_strides.get(data.axis).copied().unwrap_or(0);

    let mut row = 0;
    while data.rows - row >= L::WIDTH {
        let mut source_origin = [0usize; 8];
        let mut destination_origin = [0usize; 8];
        for lane in 0..L::WIDTH {
            source_origin[lane] = row_origin(
                data.shape,
                data.source_strides,
                data.source_base,
                data.axis,
                row + lane,
            );
            destination_origin[lane] =
                row_origin(data.shape, data.out_strides, 0, data.axis, row + lane);
        }

        let mut carry = L::splat(0.0);
        for index in (0..data.extent).rev() {
            let mut values = [0.0f64; 8];
            for lane in 0..L::WIDTH {
                values[lane] = f64::from(read_f32(
                    data.source,
                    along(source_origin[lane], source_stride, index),
                ));
            }

            // SAFETY: the first WIDTH lanes are initialized. Carry is not reloaded from the store.
            carry = carry.add(unsafe { L::load(values.as_ptr()) });
            let mut acc = [0.0f64; 8];
            // SAFETY: acc covers every lane; the published value narrows after the add.
            unsafe { carry.store(acc.as_mut_ptr()) };

            for lane in 0..L::WIDTH {
                write_f32(
                    data.destination,
                    along(destination_origin[lane], destination_stride, index),
                    acc[lane] as f32,
                );
            }
        }

        row += L::WIDTH;
    }

    for row in row..data.rows {
        reverse_row(data, row);
    }
}

fn reverse_row(data: &SumRows<'_>, row: usize) {
    let source_origin = row_origin(
        data.shape,
        data.source_strides,
        data.source_base,
        data.axis,
        row,
    );
    let destination_origin = row_origin(data.shape, data.out_strides, 0, data.axis, row);
    let source_stride = data.source_strides.get(data.axis).copied().unwrap_or(0);
    let destination_stride = data.out_strides.get(data.axis).copied().unwrap_or(0);

    let mut acc = 0.0f64;
    for index in (0..data.extent).rev() {
        acc += f64::from(read_f32(
            data.source,
            along(source_origin, source_stride, index),
        ));
        write_f32(
            data.destination,
            along(destination_origin, destination_stride, index),
            acc as f32,
        );
    }
}

/// Cumprod VJP. One zero and several zeros never divide by zero.
#[allow(clippy::too_many_arguments)] // Seed, input, output, and axis are the existing entry.
pub(crate) fn cumprod_vjp(
    seed: &Tensor,
    input: &Tensor,
    output: &Tensor,
    dim: i64,
) -> Result<Tensor, TensorError> {
    let seed_lease = Value::realize(seed.value())?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let axis = reduced_axis(input.shape(), dim as isize)?;
    let runtime = input.value().runtime();
    let mut checked = checkout_f32(runtime, input.shape(), input.value().dtype())?;

    if axis.rows > 0 && axis.extent > 0 {
        launch_prod(
            runtime,
            &CumprodRow {
                seed: seed_lease.as_ptr(),
                input: input_lease.as_ptr(),
                output: output_lease.as_ptr(),
                destination: checked.allocation.as_mut_ptr(),
                shape: input.shape(),
                seed_strides: seed.layout().byte_strides(),
                seed_base: seed.layout().byte_offset(),
                input_strides: input.layout().byte_strides(),
                input_base: input.layout().byte_offset(),
                output_strides: output.layout().byte_strides(),
                output_base: output.layout().byte_offset(),
                out_strides: checked.layout.byte_strides(),
                axis: axis.axis,
                extent: axis.extent,
                rows: axis.rows,
            },
        );
    }

    drop(output_lease);
    drop(input_lease);
    drop(seed_lease);
    Ok(publish_checked(runtime, checked))
}

struct CumprodRow<'a> {
    seed: *const u8,
    input: *const u8,
    output: *const u8,
    destination: *mut u8,
    shape: &'a [usize],
    seed_strides: &'a [isize],
    seed_base: usize,
    input_strides: &'a [isize],
    input_base: usize,
    output_strides: &'a [isize],
    output_base: usize,
    out_strides: &'a [isize],
    axis: usize,
    extent: usize,
    rows: usize,
}

fn launch_prod(runtime: &Runtime, data: &CumprodRow<'_>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = f64_isa(runtime, data.rows) {
        // SAFETY: `f64_isa` returns only an ISA present in the runtime mask.
        unsafe {
            match isa {
                Isa::Sse => prod_sse(data),
                Isa::Avx2 => prod_avx2(data),
                Isa::Avx512 => prod_avx512(data),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = runtime;
    for row in 0..data.rows {
        cumprod_row(data, row);
    }
}

macro_rules! prod_isa {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// The named target feature is available and `data` covers its rows.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(data: &CumprodRow<'_>) {
            use crate::ops::shared::lanes::$lanes;
            prod_rows::<$lanes>(data);
        }
    };
}

prod_isa!(prod_sse, "sse2", F64x2);
prod_isa!(prod_avx2, "avx2", F64x4);
prod_isa!(prod_avx512, "avx512f", F64x8);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn prod_rows<L: LaneOps<Elem = f64>>(data: &CumprodRow<'_>) {
    let mut row = 0;
    while data.rows - row >= L::WIDTH {
        if rows_clean(data, row, L::WIDTH) {
            prod_group::<L>(data, row);
        } else {
            for lane in 0..L::WIDTH {
                cumprod_row(data, row + lane);
            }
        }
        row += L::WIDTH;
    }

    for row in row..data.rows {
        cumprod_row(data, row);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn rows_clean(data: &CumprodRow<'_>, row: usize, width: usize) -> bool {
    let stride = data.input_strides.get(data.axis).copied().unwrap_or(0);
    for lane in 0..width {
        let origin = row_origin(
            data.shape,
            data.input_strides,
            data.input_base,
            data.axis,
            row + lane,
        );
        for index in 0..data.extent {
            if read_f32(data.input, along(origin, stride, index)) == 0.0 {
                return false;
            }
        }
    }

    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn prod_group<L: LaneOps<Elem = f64>>(data: &CumprodRow<'_>, row: usize) {
    let axis = data.axis;
    let seed_stride = data.seed_strides.get(axis).copied().unwrap_or(0);
    let input_stride = data.input_strides.get(axis).copied().unwrap_or(0);
    let output_stride = data.output_strides.get(axis).copied().unwrap_or(0);
    let destination_stride = data.out_strides.get(axis).copied().unwrap_or(0);

    let mut seed_origin = [0usize; 8];
    let mut input_origin = [0usize; 8];
    let mut output_origin = [0usize; 8];
    let mut destination_origin = [0usize; 8];

    for lane in 0..L::WIDTH {
        seed_origin[lane] = row_origin(
            data.shape,
            data.seed_strides,
            data.seed_base,
            axis,
            row + lane,
        );
        input_origin[lane] = row_origin(
            data.shape,
            data.input_strides,
            data.input_base,
            axis,
            row + lane,
        );
        output_origin[lane] = row_origin(
            data.shape,
            data.output_strides,
            data.output_base,
            axis,
            row + lane,
        );
        destination_origin[lane] = row_origin(data.shape, data.out_strides, 0, axis, row + lane);
    }

    let mut carry = L::splat(0.0);
    for index in (0..data.extent).rev() {
        let mut products = [0.0f64; 8];
        let mut inputs = [0.0f32; 8];
        for lane in 0..L::WIDTH {
            let y = read_f32(
                data.output,
                along(output_origin[lane], output_stride, index),
            );
            let gy = read_f32(data.seed, along(seed_origin[lane], seed_stride, index));
            products[lane] = f64::from(gy * y);
            inputs[lane] = read_f32(data.input, along(input_origin[lane], input_stride, index));
        }

        // SAFETY: products has WIDTH initialized lanes. Carry stays the widened sum.
        carry = carry.add(unsafe { L::load(products.as_ptr()) });
        let mut acc = [0.0f64; 8];
        // SAFETY: acc covers every lane. The quotient is formed after the f32 narrowing.
        unsafe { carry.store(acc.as_mut_ptr()) };

        for lane in 0..L::WIDTH {
            write_f32(
                data.destination,
                along(destination_origin[lane], destination_stride, index),
                (acc[lane] as f32) / inputs[lane],
            );
        }
    }
}

fn cumprod_row(row_data: &CumprodRow<'_>, row: usize) {
    let axis = row_data.axis;
    let extent = row_data.extent;
    let seed_origin = row_origin(
        row_data.shape,
        row_data.seed_strides,
        row_data.seed_base,
        axis,
        row,
    );
    let input_origin = row_origin(
        row_data.shape,
        row_data.input_strides,
        row_data.input_base,
        axis,
        row,
    );
    let output_origin = row_origin(
        row_data.shape,
        row_data.output_strides,
        row_data.output_base,
        axis,
        row,
    );
    let destination_origin = row_origin(row_data.shape, row_data.out_strides, 0, axis, row);
    let seed_stride = row_data.seed_strides.get(axis).copied().unwrap_or(0);
    let input_stride = row_data.input_strides.get(axis).copied().unwrap_or(0);
    let output_stride = row_data.output_strides.get(axis).copied().unwrap_or(0);
    let destination_stride = row_data.out_strides.get(axis).copied().unwrap_or(0);

    let load = |origin: usize, stride: isize, index: usize, source: *const u8| {
        read_f32(source, along(origin, stride, index))
    };

    let mut first = extent;
    let mut second = extent;
    for index in 0..extent {
        if load(input_origin, input_stride, index, row_data.input) == 0.0 {
            if first == extent {
                first = index;
            } else if second == extent {
                second = index;
                break;
            }
        }
    }

    for index in 0..extent {
        write_f32(
            row_data.destination,
            along(destination_origin, destination_stride, index),
            0.0,
        );
    }

    if first == extent {
        let mut acc = 0.0f64;
        for index in (0..extent).rev() {
            let y = load(output_origin, output_stride, index, row_data.output);
            let gy = load(seed_origin, seed_stride, index, row_data.seed);
            acc += f64::from(gy * y);
            let x = load(input_origin, input_stride, index, row_data.input);
            write_f32(
                row_data.destination,
                along(destination_origin, destination_stride, index),
                (acc as f32) / x,
            );
        }
        return;
    }

    if first > 0 {
        let mut acc = 0.0f64;
        for index in (0..first).rev() {
            let y = load(output_origin, output_stride, index, row_data.output);
            let gy = load(seed_origin, seed_stride, index, row_data.seed);
            acc += f64::from(gy * y);
            let x = load(input_origin, input_stride, index, row_data.input);
            write_f32(
                row_data.destination,
                along(destination_origin, destination_stride, index),
                (acc as f32) / x,
            );
        }
    }

    let prefix = if first == 0 {
        1.0
    } else {
        load(output_origin, output_stride, first - 1, row_data.output)
    };
    let mut running = prefix;
    let mut total = 0.0f64;

    for index in first..second {
        if index > first {
            running *= load(input_origin, input_stride, index, row_data.input);
        }
        total += f64::from(load(seed_origin, seed_stride, index, row_data.seed) * running);
    }

    write_f32(
        row_data.destination,
        along(destination_origin, destination_stride, first),
        total as f32,
    );
}
