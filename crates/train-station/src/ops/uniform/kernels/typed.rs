//! Typed sampling attributes and direct stores shared with the normal constructor.

use crate::dtype::{Bf16, C64_DTYPE, C128_DTYPE, Dtype, F16, NumericKind};
use crate::operation::OperationKey;
use crate::ops::{
    Distribution, GeneratorState, shared::construction::invalid, shared::random::RandomAttributes,
};
use crate::tensor::Layout;
use crate::{ErrorKind, F32_DTYPE, Tensor, TensorError, TensorOptions};

#[derive(Clone, Debug)]
pub(crate) struct SamplingAttributes {
    pub random: RandomAttributes,
    pub dtype: &'static Dtype,
}

impl SamplingAttributes {
    pub fn new(
        shape: &[usize],
        generator: GeneratorState,
        sampling: (Distribution, bool, &'static Dtype),
    ) -> Result<Self, TensorError> {
        let (distribution, uniform, dtype) = sampling;

        if dtype == &F32_DTYPE {
            return Ok(Self {
                random: RandomAttributes::new(shape, generator, (distribution, uniform))?,
                dtype,
            });
        }

        distribution.validate(false)?;
        if dtype != &C64_DTYPE && dtype != &C128_DTYPE {
            real_dtype(dtype)?;
        }

        if uniform {
            let maximum = match NumericKind::from_identity(dtype.identity()) {
                Some(NumericKind::F16) => 65_504.0,
                Some(NumericKind::Bf16) => f64::from(Bf16::from_bits(0x7f7f).to_f32()),
                Some(NumericKind::C64) => f64::from(f32::MAX),
                _ => f64::MAX,
            };
            let location = distribution.loc;
            let width = distribution.scale;

            if location.abs() > maximum || (location + width).abs() > maximum || width > maximum {
                return Err(invalid("uniform bounds exceed the output dtype"));
            }
        }

        let layout = Layout::from_shape(shape, dtype.element_stride())?;
        generator.validate(layout.numel())?;

        Ok(Self {
            random: RandomAttributes {
                shape: shape.iter().copied().collect(),
                generator,
                distribution,
            },
            dtype,
        })
    }

    pub fn key(&self) -> OperationKey {
        if self.dtype == &F32_DTYPE {
            return self.random.key();
        }

        let mut bytes = Vec::with_capacity(34 + self.random.shape.len() * 8);
        bytes.push(2);
        bytes.push(NumericKind::from_identity(self.dtype.identity()).unwrap() as u8);
        bytes.extend(self.random.generator.seed.to_le_bytes());
        bytes.extend(self.random.generator.counter.to_le_bytes());
        bytes.extend(self.random.distribution.loc.to_bits().to_le_bytes());
        bytes.extend(self.random.distribution.scale.to_bits().to_le_bytes());

        for &dimension in self.random.shape.as_ref() {
            bytes.extend((dimension as u64).to_le_bytes());
        }

        OperationKey::new(bytes)
    }
}

pub(crate) fn real_dtype(dtype: &'static Dtype) -> Result<(), TensorError> {
    match NumericKind::from_identity(dtype.identity()) {
        Some(
            kind @ (NumericKind::F32 | NumericKind::F64 | NumericKind::F16 | NumericKind::Bf16),
        ) if kind.dtype() == dtype => Ok(()),
        _ => Err(TensorError::new(
            ErrorKind::Dtype,
            "constructor requires a built-in real float dtype",
        )),
    }
}

pub(crate) fn place(tensor: Tensor, options: TensorOptions) -> Result<Tensor, TensorError> {
    match options.device {
        Some(device) => tensor.to_device(&device),
        None => Ok(tensor),
    }
}

pub(crate) trait Sample: Copy {
    const UNIFORM_SHIFT: u32;
    fn rounded(value: f64) -> Self;
    fn widened(self) -> f64;
    fn next_down(self) -> Self;
}

impl Sample for f32 {
    const UNIFORM_SHIFT: u32 = 40;
    #[inline]
    fn rounded(value: f64) -> Self {
        value as Self
    }
    #[inline]
    fn widened(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn next_down(self) -> Self {
        self.next_down()
    }
}

impl Sample for f64 {
    const UNIFORM_SHIFT: u32 = 11;
    #[inline]
    fn rounded(value: f64) -> Self {
        value
    }
    #[inline]
    fn widened(self) -> f64 {
        self
    }
    #[inline]
    fn next_down(self) -> Self {
        self.next_down()
    }
}

macro_rules! half_sample {
    ($element:ty) => {
        impl Sample for $element {
            const UNIFORM_SHIFT: u32 = 40;
            #[inline]
            fn rounded(value: f64) -> Self {
                Self::from_f64(value)
            }
            #[inline]
            fn widened(self) -> f64 {
                f64::from(self.to_f32())
            }
            #[inline]
            fn next_down(self) -> Self {
                let bits = self.to_bits();
                Self::from_bits(if bits & 0x7fff == 0 {
                    0x8001
                } else if bits & 0x8000 == 0 {
                    bits - 1
                } else {
                    bits + 1
                })
            }
        }
    };
}

half_sample!(F16);
half_sample!(Bf16);
