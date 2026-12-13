//! Explicit-dtype CPU bodies over bounded converted tiles and canonical row trees.

use std::ops::Add;

use crate::TensorError;
use crate::dtype::{Bf16, Bool, C64, C128, F16, NumericKind};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::ops::shared::axis_rows::reduced_axis;
use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::row_walk::for_output_rows;

use super::dtype_arithmetic::{Arithmetic, Float, Storage, tree};
use super::dtype_load::{ConvertedRow, Mapping, store};
use super::dtyped::{CUMPROD, CUMSUM, LOG_SOFTMAX, MEAN, NORM, PRODUCT, Request, SOFTMAX, SUM};

pub(in crate::ops::sum) fn execute<const KIND: u8>(
    request: &Request,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if KIND == NORM
        && matches!(
            NumericKind::from_identity(request.dtype),
            Some(NumericKind::C64 | NumericKind::C128)
        )
    {
        return crate::ops::norm::execute_complex((&request.options, request.power()), call);
    }
    if canonical_half::<KIND>(request, call) {
        return publish_canonical_half::<KIND>(request, call);
    }

    let target = NumericKind::from_identity(request.dtype).expect("inferred built-in dtype");
    macro_rules! run {
        ($storage:ty) => {
            run::<$storage, KIND>(request, call)
        };
    }
    macro_rules! run_float {
        ($storage:ty) => {
            if matches!(KIND, NORM | SOFTMAX | LOG_SOFTMAX) {
                run_float::<$storage, KIND>(request, call)
            } else {
                run!($storage)
            }
        };
    }

    match target {
        NumericKind::F32 => run_float!(f32),
        NumericKind::F64 => run_float!(f64),
        NumericKind::F16 => run_float!(F16),
        NumericKind::Bf16 => run_float!(Bf16),
        NumericKind::Bool => run!(Bool),
        NumericKind::I8 => run!(i8),
        NumericKind::U8 => run!(u8),
        NumericKind::I16 => run!(i16),
        NumericKind::U16 => run!(u16),
        NumericKind::I32 => run!(i32),
        NumericKind::U32 => run!(u32),
        NumericKind::I64 => run!(i64),
        NumericKind::U64 => run!(u64),
        NumericKind::I128 => run!(i128),
        NumericKind::U128 => run!(u128),
        NumericKind::C64 => run!(C64),
        NumericKind::C128 => run!(C128),
    }
}

struct Rows<'a> {
    source: *const u8,
    destination: *mut u8,
    source_layout: &'a Layout,
    destination_layout: &'a Layout,
    source_kind: NumericKind,
}
// SAFETY: joined row launches retain both leases and layouts; output rows are disjoint.
unsafe impl Sync for Rows<'_> {}

impl<'a> Rows<'a> {
    fn bind(call: &mut KernelCall<'a>) -> Self {
        let input = call.inputs()[0];
        Self {
            source: input.as_ptr(),
            destination: call.outputs()[0].as_mut_ptr(),
            source_layout: input.spec().layout,
            destination_layout: call.outputs()[0].spec().layout,
            source_kind: NumericKind::from_identity(input.spec().dtype).expect("inferred source"),
        }
    }

    fn row<'row, S: Storage>(&'row self, mapping: Mapping<'row>) -> ConvertedRow<'row, S> {
        ConvertedRow::new((self.source, self.source_layout, self.source_kind), mapping)
    }
}

fn canonical_half<const KIND: u8>(request: &Request, call: &KernelCall<'_>) -> bool {
    if !matches!(KIND, SUM | MEAN | PRODUCT) {
        return false;
    }
    let input = call.inputs()[0].spec().dtype;
    crate::ops::shared::half_reduce::is_half(input)
        && (request.dtype == crate::dtype::F32_DTYPE.identity() || request.dtype == input)
}

fn publish_canonical_half<const KIND: u8>(
    request: &Request,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let options = &request.options;

    if KIND == MEAN {
        crate::ops::shared::half_reduce::execute::<{ crate::ops::shared::half_reduce::MEAN }>(
            call, options,
        )?;
    } else if KIND == PRODUCT {
        crate::ops::shared::half_reduce::execute::<{ crate::ops::shared::half_reduce::PRODUCT }>(
            call, options,
        )?;
    } else {
        crate::ops::shared::half_reduce::execute::<{ crate::ops::shared::half_reduce::SUM }>(
            call, options,
        )?;
    }

    Ok(KernelOutcome::Ready)
}

fn run<S: Storage, const KIND: u8>(
    request: &Request,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let rows = Rows::bind(call);

    if rows.destination_layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    if KIND == CUMSUM || KIND == CUMPROD {
        let axis = reduced_axis(rows.source_layout.shape(), request.dim())?;
        for_output_rows(call, axis.rows, |row| {
            let mapping = Mapping::Axis {
                axis: axis.axis,
                row,
                extent: axis.extent,
            };
            let mut source = rows.row::<S>(mapping);
            let mut carry = if KIND == CUMPROD {
                S::Carry::ONE
            } else {
                S::Carry::ZERO
            };

            for index in 0..axis.extent {
                let value = source.read(index).carry();
                carry = if KIND == CUMPROD {
                    carry.multiply(value)
                } else {
                    carry.add(value)
                };
                store(
                    rows.destination,
                    mapping.offset(rows.destination_layout, index),
                    S::publish(carry),
                );
            }
        })?;
    } else {
        let plan = Reduction::prepare(rows.source_layout.shape(), &request.options)?;
        for_output_rows(call, plan.output_count(), |row| {
            let mut source = rows.row::<S>(Mapping::Reduction(&plan, row));
            let mut value = tree(plan.reduced_extent(), KIND == PRODUCT, |index| {
                source.read(index).widen()
            });
            if KIND == MEAN {
                value = value.divide_count(plan.reduced_extent());
            }
            store(
                rows.destination,
                rows.destination_layout.byte_offset() + row * size_of::<S>(),
                S::narrow(value),
            );
        })?;
    }
    Ok(KernelOutcome::Ready)
}

fn run_float<S: Storage, const KIND: u8>(
    request: &Request,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError>
where
    S::Accumulator: Float,
{
    let rows = Rows::bind(call);
    if rows.destination_layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    if KIND == NORM {
        let plan = Reduction::prepare(rows.source_layout.shape(), &request.options)?;
        for_output_rows(call, plan.output_count(), |row| {
            let mut source = rows.row::<S>(Mapping::Reduction(&plan, row));
            let value = norm(&mut source, request.power());
            store(
                rows.destination,
                rows.destination_layout.byte_offset() + row * size_of::<S>(),
                S::narrow(value),
            );
        })?;
    } else {
        let axis = reduced_axis(rows.source_layout.shape(), request.dim())?;
        for_output_rows(call, axis.rows, |row| {
            let mapping = Mapping::Axis {
                axis: axis.axis,
                row,
                extent: axis.extent,
            };
            let mut source = rows.row::<S>(mapping);
            let statistics = statistics(&mut source);
            let shift = statistics.sum.ln();

            for index in 0..axis.extent {
                let value = source.read(index).widen();
                let result = if statistics.maximum.is_nan()
                    || statistics.maximum.abs() == S::Accumulator::INFINITY
                {
                    S::Accumulator::NAN
                } else if KIND == LOG_SOFTMAX {
                    value.subtract(statistics.maximum).subtract(shift)
                } else {
                    value
                        .subtract(statistics.maximum)
                        .exp()
                        .divide(statistics.sum)
                };
                store(
                    rows.destination,
                    mapping.offset(rows.destination_layout, index),
                    S::narrow(result),
                );
            }
        })?;
    }
    Ok(KernelOutcome::Ready)
}

fn norm<S: Storage>(source: &mut ConvertedRow<'_, S>, order: f32) -> S::Accumulator
where
    S::Accumulator: Float,
{
    let count = source.extent();

    if order == 0.0 {
        let nonzero = (0..count)
            .filter(|&index| source.read(index).widen() != S::Accumulator::ZERO)
            .count();
        return S::Accumulator::count(nonzero);
    }

    if count == 1 {
        return source.read(0).widen().abs();
    }

    if order.is_infinite() {
        let mut best = if order > 0.0 {
            S::Accumulator::ZERO
        } else {
            S::Accumulator::INFINITY
        };
        for index in 0..count {
            let value = source.read(index).widen().abs();
            if value.is_nan() {
                return value;
            }
            if (order > 0.0 && value > best) || (order < 0.0 && value < best) {
                best = value;
            }
        }
        return best;
    }

    let total = tree(count, false, |index| {
        let value = source.read(index).widen();
        if order == 1.0 {
            value.abs()
        } else if order == 2.0 {
            value.multiply(value)
        } else {
            value.abs().power(S::Accumulator::from_f32(order))
        }
    });

    if order == 2.0 {
        total.sqrt()
    } else {
        total.power(S::Accumulator::ONE.divide(S::Accumulator::from_f32(order)))
    }
}

#[derive(Clone, Copy)]
struct Statistics<F> {
    maximum: F,
    sum: F,
}

impl<F: Float> CanonicalFloat for Statistics<F> {
    const ZERO: Self = Self {
        maximum: F::NEG_INFINITY,
        sum: F::ZERO,
    };
}

impl<F: Float> Add for Statistics<F> {
    type Output = Self;
    fn add(self, right: Self) -> Self {
        let maximum = first_max(self.maximum, right.maximum);
        let sum = if maximum == F::ZERO.subtract(F::INFINITY) {
            F::ZERO
        } else {
            self.sum
                .multiply(self.maximum.subtract(maximum).exp())
                .add(right.sum.multiply(right.maximum.subtract(maximum).exp()))
        };

        Self { maximum, sum }
    }
}

fn first_max<F: Float>(left: F, right: F) -> F {
    if left.is_nan() || (left >= right && !right.is_nan()) {
        left
    } else {
        right
    }
}

fn statistics<S: Storage>(source: &mut ConvertedRow<'_, S>) -> Statistics<S::Accumulator>
where
    S::Accumulator: Float,
{
    let count = source.extent();
    let block_size = 16 * S::Accumulator::LANES;

    reduce_blocks((0, count.div_ceil(block_size)), |block| {
        let start = block * block_size;
        let end = count.min(start + block_size);

        let mut maximum = source.read(start).widen();
        for index in start + 1..end {
            maximum = first_max(maximum, source.read(index).widen());
        }

        let sum = if maximum == S::Accumulator::ZERO.subtract(S::Accumulator::INFINITY) {
            S::Accumulator::ZERO
        } else {
            // A block starts at a canonical block boundary; its local tree is unchanged.
            tree(end - start, false, |index| {
                source.read(start + index).widen().subtract(maximum).exp()
            })
        };

        Statistics { maximum, sum }
    })
}
