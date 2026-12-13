//! Integer convolution for the dtypes in ATen's `AT_DISPATCH_ALL_TYPES` slow path.
//!
//! Products wrap in the storage width. There is no integer gradient.

use super::pack::{Bias, Cursor, Kind, Operand, Task, output_indices};
use crate::dtype::DtypeIdentity;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::ops::{
    conv::element::Element,
    conv::{Conv, conv_stride},
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

pub(in crate::ops::conv) fn is_integer(dtype: DtypeIdentity) -> bool {
    dtype == crate::I8_DTYPE.identity()
        || dtype == crate::U8_DTYPE.identity()
        || dtype == crate::I16_DTYPE.identity()
        || dtype == crate::I32_DTYPE.identity()
        || dtype == crate::I64_DTYPE.identity()
}

macro_rules! int_element {
    ($scalar:ty) => {
        impl Element for $scalar {
            type Accumulator = Self;
            const ZERO: Self = 0;
            #[inline]
            fn widen(self) -> Self {
                self
            }
            #[inline]
            fn narrow(value: Self) -> Self {
                value
            }
        }
    };
}
int_element!(i8);
int_element!(u8);
int_element!(i16);
int_element!(i32);
int_element!(i64);

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct IntegerKernel<const D: usize>;

// SAFETY: supports admits matching integer operands and the geometry inference stored. Each
// output element is written once before the ranks join.
unsafe impl<const D: usize> Kernel for IntegerKernel<D> {
    type Attributes = Conv<D>;

    fn supports(&self, attributes: &Conv<D>, signature: KernelSignature<'_>) -> bool {
        let expected = 2 + usize::from(attributes.has_bias());

        signature.inputs.len() == expected
            && signature.outputs.len() == 1
            && is_integer(signature.inputs[0].dtype)
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == signature.inputs[0].dtype
                        && spec.device == crate::runtime::CPU_DEVICE
                        && spec.layout.element_stride() == conv_stride(spec.dtype).unwrap_or(0)
                })
            && signature.outputs[0].layout.is_contiguous()
    }

    fn configurations(
        &self,
        attributes: &Conv<D>,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        crate::ops::conv::configuration::configurations(
            (attributes.geometry, Kind::Forward, attributes.has_bias()),
            query,
            IsaLane::Scalar,
        )
    }

    fn run(
        &self,
        attributes: &Conv<D>,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let dtype = call.inputs()[0].spec().dtype;
        if dtype == crate::I8_DTYPE.identity() {
            drive::<i8, D>(attributes, &mut call)
        } else if dtype == crate::U8_DTYPE.identity() {
            drive::<u8, D>(attributes, &mut call)
        } else if dtype == crate::I16_DTYPE.identity() {
            drive::<i16, D>(attributes, &mut call)
        } else if dtype == crate::I32_DTYPE.identity() {
            drive::<i32, D>(attributes, &mut call)
        } else {
            drive::<i64, D>(attributes, &mut call)
        }
    }
}

pub(in crate::ops::conv) fn install<const D: usize>(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: super::cpu::identity::<D>(false),
            identity: KernelIdentity {
                name: if D == 1 {
                    "conv1d_int_cpu"
                } else {
                    "conv2d_int_cpu"
                },
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY + 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        IntegerKernel::<D>,
    )
}

fn drive<S, const D: usize>(
    attributes: &Conv<D>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError>
where
    S: Element<Accumulator = S> + Wrapping + Copy,
{
    let task = Task::<S> {
        geometry: attributes.geometry,
        kind: Kind::Forward,
        left: Operand::new::<D>(call.inputs()[0], false),
        right: Operand::new::<D>(call.inputs()[1], true),
        bias: attributes.has_bias().then(|| Bias::new(call.inputs()[2])),
    };

    let output = call.outputs()[0].as_mut_ptr();
    let (rows, columns, depth) = task.dimensions();
    let geometry = attributes.geometry;
    let tiles = rows * columns;

    {
        for job in 0..geometry.groups * tiles {
            let group = job / tiles.max(1);
            let row = job % tiles.max(1) / columns.max(1);
            let column = job % columns.max(1);
            let position = Cursor::new(row, task.row_shape());
            let mut sum = S::ZERO;
            let mut inner = Cursor::new(0, task.k_shape());

            for _ in 0..depth {
                let right = task.right_value(group, (inner.index, column));
                let left = task.left_value(group, (position.index, inner.index));
                sum = left.product(right, sum);
                inner.advance();
            }

            let bias = task.bias.map(|bias| bias.read(group * columns + column));
            let value = bias.map_or(sum, |bias| sum.add(bias));
            let (base, stride) = output_indices((geometry, Kind::Forward), group, row);

            // SAFETY: the serial driver owns this in-bounds output element.
            unsafe { output.cast::<S>().add(base + column * stride).write(value) };
        }
    }

    Ok(KernelOutcome::Ready)
}

trait Wrapping: Sized {
    fn product(self, other: Self, accumulated: Self) -> Self;
    fn add(self, other: Self) -> Self;
}
macro_rules! wrapping {
    ($scalar:ty) => {
        impl Wrapping for $scalar {
            #[inline]
            fn product(self, other: Self, accumulated: Self) -> Self {
                self.wrapping_mul(other).wrapping_add(accumulated)
            }
            #[inline]
            fn add(self, other: Self) -> Self {
                <$scalar>::wrapping_add(self, other)
            }
        }
    };
}
wrapping!(i8);
wrapping!(u8);
wrapping!(i16);
wrapping!(i32);
wrapping!(i64);

#[cfg(test)]
mod tests;
