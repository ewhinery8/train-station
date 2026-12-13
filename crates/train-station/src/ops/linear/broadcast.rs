//! Portable fallback for bias layouts the packed scalar/vector epilogue cannot read.
//! Existing scalar/vector calls keep their packed kernels and schedules.

use crate::dtype::{Bf16, F16, Half};
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::ops::matmul::{GemmElement, row_tree};
use crate::ops::shared::int::dispatch::IntLane;

use super::shape::{bias_is_fused, bias_layout, simple_bias};

pub(super) fn needed(call: &KernelCall<'_>) -> bool {
    let inputs = call.inputs();
    let Some(bias) = inputs.get(2) else {
        return false;
    };
    !simple_bias(&[inputs[0].spec(), inputs[1].spec(), bias.spec()])
}

pub(super) fn run_real(call: &mut KernelCall<'_>) {
    match call.inputs()[0].spec().dtype.name {
        "f32" => project::<f32>(call),
        "f64" => project::<f64>(call),
        "f16" => project::<F16>(call),
        "bf16" => project::<Bf16>(call),
        _ => unreachable!("real linear signature"),
    }
}

pub(super) fn run_integer(call: &mut KernelCall<'_>) {
    match IntLane::of(call.inputs()[0].spec().dtype).expect("integer linear signature") {
        IntLane::U8 => project::<u8>(call),
        IntLane::I8 => project::<i8>(call),
        IntLane::U16 => project::<u16>(call),
        IntLane::I16 => project::<i16>(call),
        IntLane::U32 => project::<u32>(call),
        IntLane::I32 => project::<i32>(call),
        IntLane::U64 => project::<u64>(call),
        IntLane::I64 => project::<i64>(call),
        IntLane::U128 => project::<u128>(call),
        IntLane::I128 => project::<i128>(call),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum BiasMode {
    Unfused,
    Fused,
    FusedEmpty,
}

trait ProjectionElement: Copy {
    type Accumulator;
    const ZERO: Self::Accumulator;
    fn accumulate(self, right: Self, total: Self::Accumulator) -> Self::Accumulator;
    fn finish(total: Self::Accumulator, bias: Self, mode: BiasMode) -> Self;

    /// The one-column tree of an input row and a weight row at their byte strides, for the
    /// dtypes whose matrix-vector product is that tree; `None` keeps the chain.
    ///
    /// # Safety
    /// Both rows hold `terms` initialized elements at their strides.
    #[inline]
    unsafe fn tree(_rows: [(*const u8, isize); 2], _terms: usize) -> Option<Self::Accumulator> {
        None
    }
}

macro_rules! float_element {
    ($element:ty) => {
        impl ProjectionElement for $element {
            type Accumulator = Self;
            const ZERO: Self = 0.0;

            #[inline]
            fn accumulate(self, right: Self, total: Self) -> Self {
                GemmElement::mul_add(self, right, total)
            }

            #[inline]
            fn finish(total: Self, bias: Self, mode: BiasMode) -> Self {
                if mode == BiasMode::FusedEmpty {
                    bias
                } else {
                    GemmElement::finish(total) + bias
                }
            }

            #[inline]
            unsafe fn tree([left, right]: [(*const u8, isize); 2], terms: usize) -> Option<Self> {
                // SAFETY: the caller's proof for rows of this element.
                Some(unsafe {
                    row_tree::<Self>((left.0.cast(), left.1), (right.0.cast(), right.1), terms)
                })
            }
        }
    };
}
float_element!(f32);
float_element!(f64);

macro_rules! half_element {
    ($element:ty) => {
        impl ProjectionElement for $element {
            type Accumulator = f32;
            const ZERO: f32 = 0.0;

            #[inline]
            fn accumulate(self, right: Self, total: f32) -> f32 {
                self.widen().mul_add(right.widen(), total)
            }

            #[inline]
            fn finish(total: f32, bias: Self, mode: BiasMode) -> Self {
                let value = match mode {
                    BiasMode::FusedEmpty => bias.widen(),
                    BiasMode::Fused => total + bias.widen(),
                    BiasMode::Unfused => Self::narrow(total).widen() + bias.widen(),
                };
                Self::narrow(value)
            }
        }
    };
}
half_element!(F16);
half_element!(Bf16);

macro_rules! integer_element {
    ($($element:ty),+ $(,)?) => {$(
        impl ProjectionElement for $element {
            type Accumulator = Self;
            const ZERO: Self = 0;

            #[inline]
            fn accumulate(self, right: Self, total: Self) -> Self {
                self.wrapping_mul(right).wrapping_add(total)
            }

            #[inline]
            fn finish(total: Self, bias: Self, _: BiasMode) -> Self {
                total.wrapping_add(bias)
            }
        }
    )+};
}
integer_element!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);

fn project<T: ProjectionElement>(call: &mut KernelCall<'_>) {
    let [input, weight, bias] = [call.inputs()[0], call.inputs()[1], call.inputs()[2]];
    let output = call.outputs()[0].spec().layout;

    if output.numel() == 0 {
        return;
    }

    let input_layout = input.spec().layout;
    let weight_layout = weight.spec().layout;
    let bias_layout = bias_layout(input_layout, bias.spec().layout, output)
        .expect("linear inference proved the bias broadcast");
    let fused = bias_is_fused(input_layout, bias.spec().layout);
    let features = *input_layout.shape().last().expect("linear feature axis");
    let bias_mode = if !fused {
        BiasMode::Unfused
    } else if features == 0 {
        BiasMode::FusedEmpty
    } else {
        BiasMode::Fused
    };

    let columns = if weight_layout.rank() == 1 {
        1
    } else {
        weight_layout.shape()[0]
    };
    let destination = call.outputs()[0].as_mut_ptr().cast::<T>();
    // One input row beside several features is the matrix-vector product of the weight
    // whatever the bias's form (`crate::ops::matmul::Projection::Vector`).
    let vector = features != 0 && columns > 1 && output.numel() == columns;
    let stride = |layout: &Layout| layout.byte_strides()[layout.rank() - 1];

    for index in 0..output.numel() {
        let row = index / columns;
        let column = index % columns;
        let tree = if vector {
            let rows = [
                (
                    input
                        .as_ptr()
                        .wrapping_offset(offset(input_layout, row * features)),
                    stride(input_layout),
                ),
                (
                    weight
                        .as_ptr()
                        .wrapping_offset(offset(weight_layout, column * features)),
                    stride(weight_layout),
                ),
            ];
            // SAFETY: both layouts span `features` initialized elements of T from each
            // row's first element at the stride of their last axis.
            unsafe { T::tree(rows, features) }
        } else {
            None
        };
        let total = tree.unwrap_or_else(|| {
            (0..features).fold(T::ZERO, |total, lane| {
                let left = read::<T>(input.as_ptr(), input_layout, row * features + lane);
                let right = read::<T>(weight.as_ptr(), weight_layout, column * features + lane);
                left.accumulate(right, total)
            })
        });

        let value = read::<T>(bias.as_ptr(), &bias_layout, index);
        // SAFETY: inference and kernel admission prove a packed exclusive output of T;
        // each logical index is initialized exactly once, including empty contractions.
        unsafe {
            destination
                .add(index)
                .write(T::finish(total, value, bias_mode))
        };
    }
}

pub(super) fn read<T: Copy>(pointer: *const u8, layout: &Layout, index: usize) -> T {
    let offset = offset(layout, index);
    // SAFETY: callers provide a realized operand of T and a logical index within the
    // checked layout. Broadcast strides and offsets stay inside that operand's span.
    unsafe { pointer.wrapping_offset(offset).cast::<T>().read_unaligned() }
}

fn offset(layout: &Layout, mut index: usize) -> isize {
    let mut offset = layout.byte_offset() as isize;
    for axis in (0..layout.rank()).rev() {
        let size = layout.shape()[axis];
        offset += (index % size) as isize * layout.byte_strides()[axis];
        index /= size;
    }
    offset
}
