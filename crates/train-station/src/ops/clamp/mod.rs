//! Scalar-bound `clamp` (`clamp.default` with both bounds) and its one-sided forms `clamp_min` and
//! `clamp_max` on F32, F64, F16 and BF16, following ATen 2.14: the bounds are f64 Scalars (F64
//! compares them exactly; F32 and the halves convert them first, a finite bound beyond the
//! format's range is refused, as ATen's checked Scalar conversion), the
//! derivative passes the seed only strictly between them (strictly on the kept side when one-sided).
//! All ten integer dtypes keep their dtype under integer Scalar bounds ([`kernels::int`]); Bool
//! gives I64; a floating Scalar bound (even a whole-valued one) promotes the input to F32
//! (functional forms only). The Scalar kind is [`ClampScalar`].

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, DtypeIdentity, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I64_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::operation::{Operation, OperationIdentity, OperationKey};
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr, register_unary_attr_in};
use crate::ops::shared::drivers::run::PrioritySlot;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::unary::owner::{
    UnaryMessages, infer_unary_float_integer, install_registered_over,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod kernels;
mod scalar;
#[cfg(test)]
mod tests;

use kernels::cpu::{ClampGrad, ClampSideGrad};

pub use scalar::ClampScalar;

/// Which bounds a clamp applies: both, or one side with the other open (`clamp_min`, `clamp_max`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Sides {
    Both,
    Above,
    Below,
}

/// Inclusive scalar bounds of a clamp, each an exact integer or a double ([`ClampScalar`]).
///
/// One side may be open (`clamp_min`, `clamp_max`); an open side reads as the infinity that never
/// changes a value (`-inf` minimum, `+inf` maximum). Equality compares the scalar kinds, their
/// exact bits and which sides are open.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ClampBounds {
    min: ClampScalar,
    max: ClampScalar,
    sides: Sides,
}

/// Out-of-place scalar clamp to `[min, max]` (`torch.clamp`).
///
/// Applied through [`Tensor::clamp`], [`Tensor::clamp_min`] and [`Tensor::clamp_max`].
#[derive(Clone, Copy, Debug)]
pub struct Clamp {
    bounds: ClampBounds,
}

pub use kernels::cpu::f64_kernels::{
    ClampF64CpuAvx2Kernel, ClampF64CpuAvx512Kernel, ClampF64CpuScalarKernel, ClampF64CpuSseKernel,
};
pub use kernels::cpu::{
    ClampCpuAvx2Kernel, ClampCpuAvx512Kernel, ClampCpuScalarKernel, ClampCpuSseKernel,
};
pub use kernels::int::{ClampIntCpuAvx2Kernel, ClampIntCpuPortableKernel, ClampIntCpuSseKernel};

const CLAMP: OperationIdentity = OperationIdentity {
    name: "clamp",
    version: "1.0.0",
};

impl ClampBounds {
    #[inline]
    /// Captures both inclusive bounds without changing their scalar kinds.
    pub fn new(min: impl Into<ClampScalar>, max: impl Into<ClampScalar>) -> Self {
        Self {
            min: min.into(),
            max: max.into(),
            sides: Sides::Both,
        }
    }

    /// The lower bound alone (`clamp_min`): the maximum is open.
    #[inline]
    pub fn at_least(min: impl Into<ClampScalar>) -> Self {
        Self {
            sides: Sides::Above,
            ..Self::new(min, f64::INFINITY)
        }
    }

    /// The upper bound alone (`clamp_max`): the minimum is open.
    #[inline]
    pub fn at_most(max: impl Into<ClampScalar>) -> Self {
        Self {
            sides: Sides::Below,
            ..Self::new(f64::NEG_INFINITY, max)
        }
    }

    /// Whether every bound this clamp applies is an integer Scalar: an integer tensor keeps its
    /// dtype exactly then; a floating Scalar (whole-valued or not) promotes the result to F32.
    fn integral(self) -> bool {
        match self.sides {
            Sides::Both => self.min.is_integer() && self.max.is_integer(),
            Sides::Above => self.min.is_integer(),
            Sides::Below => self.max.is_integer(),
        }
    }

    /// These bounds with every whole-valued double read as an integer scalar (a fractional,
    /// infinite or NaN bound is kept), so bounds held as doubles can select the integer path of an
    /// integer tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a whole-valued bound outside the signed 64-bit Scalar range.
    pub fn whole_bounds_as_integers(self) -> Result<Self, TensorError> {
        let integer = |scalar: ClampScalar| match scalar {
            ClampScalar::Float(value)
                if value.fract() == 0.0
                    && value >= i64::MIN as f64
                    && value < -(i64::MIN as f64) =>
            {
                Ok(ClampScalar::Int(value as i64))
            }
            ClampScalar::Float(value) if value.fract() == 0.0 => Err(TensorError::new(
                ErrorKind::Dtype,
                "clamp bound is beyond the 64-bit integer Scalar range",
            )),
            kept => Ok(kept),
        };

        Ok(Self {
            min: integer(self.min)?,
            max: integer(self.max)?,
            sides: self.sides,
        })
    }

    /// Clamps `input` with these bounds: [`Tensor::clamp`] for both, [`Tensor::clamp_min`] or
    /// [`Tensor::clamp_max`] when one side is open.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp`].
    pub fn apply(self, input: &Tensor) -> Result<Tensor, TensorError> {
        input.apply_clamp(Clamp { bounds: self })
    }

    /// The lower bound as a double.
    #[inline]
    pub const fn min(self) -> f64 {
        self.min.as_f64()
    }

    /// The upper bound as a double.
    #[inline]
    pub const fn max(self) -> f64 {
        self.max.as_f64()
    }

    /// The lower bound with its Scalar kind.
    #[inline]
    pub const fn min_scalar(self) -> ClampScalar {
        self.min
    }

    /// The upper bound with its Scalar kind.
    #[inline]
    pub const fn max_scalar(self) -> ClampScalar {
        self.max
    }
}

/// The bounds a tensor of `identity` compares against, as f64: F64 keeps them; F32 and the half
/// formats convert each to f32 (round to nearest even, an integer Scalar directly) and a half
/// format then to its own, as ATen converts the Scalar to the tensor dtype. The result is exactly representable in the format, so
/// an f32 lane narrows it without loss.
pub(crate) fn bounds_in(identity: DtypeIdentity, bounds: ClampBounds) -> (f64, f64) {
    let round = |scalar: ClampScalar| {
        let narrow = scalar.as_f32();
        f64::from(if identity == F16_DTYPE.identity() {
            F16::from_f32(narrow).to_f32()
        } else if identity == BF16_DTYPE.identity() {
            Bf16::from_f32(narrow).to_f32()
        } else {
            narrow
        })
    };

    if identity == F64_DTYPE.identity() {
        (bounds.min(), bounds.max())
    } else {
        (round(bounds.min), round(bounds.max))
    }
}

/// Largest finite value of a narrower float format, `None` for F64: a finite Scalar beyond it is
/// refused (ATen compares the double against the format's range before converting).
fn format_limit(identity: DtypeIdentity) -> Option<f64> {
    if identity == F16_DTYPE.identity() {
        Some(65504.0)
    } else if identity == BF16_DTYPE.identity() {
        Some(f64::from(f32::from_bits(0x7f7f_0000)))
    } else if identity == F32_DTYPE.identity() {
        Some(f64::from(f32::MAX))
    } else {
        None
    }
}

impl Clamp {
    #[inline]
    /// Clamps to two inclusive bounds, retaining each bound's scalar kind.
    pub fn new(min: impl Into<ClampScalar>, max: impl Into<ClampScalar>) -> Self {
        Self {
            bounds: ClampBounds::new(min, max),
        }
    }

    /// The lower bound alone (`clamp_min`).
    #[inline]
    pub fn at_least(min: impl Into<ClampScalar>) -> Self {
        Self {
            bounds: ClampBounds::at_least(min),
        }
    }

    /// The upper bound alone (`clamp_max`).
    #[inline]
    pub fn at_most(max: impl Into<ClampScalar>) -> Self {
        Self {
            bounds: ClampBounds::at_most(max),
        }
    }

    #[inline]
    /// Bounds and open-side policy captured by this operation.
    pub const fn bounds(self) -> ClampBounds {
        self.bounds
    }
}

impl PartialEq for Clamp {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bounds == other.bounds
    }
}

impl Eq for Clamp {}

impl std::hash::Hash for Clamp {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.bounds.hash(state);
    }
}

impl Operation for Clamp {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = ClampBounds;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.bounds
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[crate::operation::TensorSpec<&crate::layout::Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        let inferred = infer_unary_float_integer(
            UnaryMessages {
                shape: "clamp requires one input",
                dtype: "clamp requires a real floating dtype",
                device: "clamp requires cpu",
            },
            (kernels::int::DTYPES, 0),
            inputs,
        )?;

        if let Some(input) = inputs.first()
            && IntLane::of(input.dtype).is_some()
        {
            kernels::int::integer_args(input.dtype, *attributes)?;
        }
        if let Some(limit) = inputs.first().and_then(|input| format_limit(input.dtype)) {
            let beyond = |bound: f64| bound.is_finite() && bound.abs() > limit;
            if beyond(attributes.min()) || beyond(attributes.max()) {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "clamp bound cannot be converted to the tensor's float format without overflow",
                ));
            }
        }

        Ok(inferred)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        // Each bound's exact bits (an integer Scalar's are its two's complement), then the kinds
        // (bit 0 minimum, bit 1 maximum integer) and the sides.
        let bits = |scalar: ClampScalar| match scalar {
            ClampScalar::Int(value) => value as u64,
            ClampScalar::Float(value) => value.to_bits(),
        };

        let kinds =
            u8::from(attributes.min.is_integer()) | u8::from(attributes.max.is_integer()) << 1;

        let mut bytes = [0u8; 18];
        bytes[..8].copy_from_slice(&bits(attributes.min).to_le_bytes());
        bytes[8..16].copy_from_slice(&bits(attributes.max).to_le_bytes());
        bytes[16] = kinds;
        bytes[17] = attributes.sides as u8;

        Some(OperationKey::new(bytes))
    }
}

impl Differentiation for Clamp {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "clamp cotangent is missing"))?;

        let input = saved[0].tensor()?;
        let (min, max) = bounds_in(input.dtype().identity(), *attributes);

        let gradient = match attributes.sides {
            Sides::Both => binary_vjp_dtyped(ClampGrad { min, max }, seed, &input)?,
            Sides::Above => binary_vjp_dtyped(ClampSideGrad::<true> { bound: min }, seed, &input)?,
            Sides::Below => binary_vjp_dtyped(ClampSideGrad::<false> { bound: max }, seed, &input)?,
        };

        Ok(vec![gradient])
    }
}

pub(crate) fn install_clamp(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<Clamp>(builder, (CLAMP, kernels::int::DTYPES), install_kernels)
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    kernels::int::install_int_kernels(builder)?;

    register_unary_attr(
        builder,
        CLAMP,
        UnaryAttrNames {
            scalar: "clamp_cpu_scalar",
            sse: "clamp_cpu_sse",
            avx2: "clamp_cpu_avx2",
            avx512: "clamp_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::ClampCpuScalarKernel,
            kernels::cpu::ClampCpuSseKernel,
            kernels::cpu::ClampCpuAvx2Kernel,
            kernels::cpu::ClampCpuAvx512Kernel,
        ),
    )?;
    register_unary_attr_in(
        builder,
        CLAMP,
        UnaryAttrNames {
            scalar: "clamp_f64_cpu_scalar",
            sse: "clamp_f64_cpu_sse",
            avx2: "clamp_f64_cpu_avx2",
            avx512: "clamp_f64_cpu_avx512",
            version: "1.0.0",
        },
        PrioritySlot::F64,
        (
            kernels::cpu::f64_kernels::ClampF64CpuScalarKernel,
            kernels::cpu::f64_kernels::ClampF64CpuSseKernel,
            kernels::cpu::f64_kernels::ClampF64CpuAvx2Kernel,
            kernels::cpu::f64_kernels::ClampF64CpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Applies `clamp` with ATen's promotion for integers and Bool: integer Scalar bounds
    /// keep an integer dtype (Bool gives I64), a floating Scalar promotes the input to F32 first.
    /// The in-place forms then fail on the dtype change, as ATen's "result type can't be cast".
    /// Complex inputs are left to the operation's `Dtype` error.
    fn apply_clamp(&self, clamp: Clamp) -> Result<Self, TensorError> {
        let identity = self.dtype().identity();
        let promotes = identity == BOOL_DTYPE.identity() || kernels::int::range(identity).is_some();

        if !promotes {
            return self.apply(clamp);
        }
        if !clamp.bounds.integral() {
            return self.cast(&F32_DTYPE)?.apply(clamp);
        }
        if identity == BOOL_DTYPE.identity() {
            return self.cast(&I64_DTYPE)?.apply(clamp);
        }

        self.apply(clamp)
    }

    /// Out-of-place scalar clamp, `min(max(x, min), max)` (`torch.clamp`).
    ///
    /// Supports the real floats, the ten integer dtypes and Bool on CPU. The bounds are
    /// [`ClampScalar`]s: an integer up to 64 bits is exact and an `f32` widens exactly. F64
    /// compares the bounds as given; F32 and the halves first convert each bound to the format
    /// (round to nearest even).
    ///
    /// An integer tensor keeps its dtype under integer bounds and Bool gives I64. A floating
    /// bound, even a whole-valued one such as `3.0`, promotes an integer or Bool input to F32;
    /// the in-place forms refuse that dtype change.
    ///
    /// As in ATen, reversed bounds are allowed and give `max` for every ordered input, a NaN
    /// bound gives NaN everywhere, and NaN input stays NaN. The derivative passes the gradient
    /// only strictly between the bounds; it is exactly `+0` at `min` and `max`, outside them, for
    /// NaN input and for reversed, equal or NaN bounds.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for an unsupported dtype, a finite bound outside the F32, F16 or BF16
    /// range, or a bound outside an integer dtype's range. [`ErrorKind::Device`] for a non-CPU
    /// input.
    pub fn clamp(
        &self,
        min: impl Into<ClampScalar>,
        max: impl Into<ClampScalar>,
    ) -> Result<Self, TensorError> {
        self.apply_clamp(Clamp::new(min, max))
    }

    /// In-place [`Tensor::clamp`]: writes the result into `self`.
    ///
    /// An integer `self` accepts only integer bounds and a Bool `self` is refused, because the
    /// result would change dtype.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp`], plus [`ErrorKind::Dtype`] if the result does not have `self`'s dtype
    /// and [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is
    /// on. A failed call leaves `self` unchanged.
    pub fn clamp_(
        &mut self,
        min: impl Into<ClampScalar>,
        max: impl Into<ClampScalar>,
    ) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.clamp(min, max)?;
        self.commit_snapshot("clamp_", result)
    }
}

impl Tensor {
    /// Out-of-place lower bound alone, `max(x, min)` (`torch.clamp_min`).
    ///
    /// As [`Tensor::clamp`] with the maximum open: NaN input stays NaN and a NaN bound gives NaN
    /// everywhere. The derivative passes the gradient only strictly above the bound (so an
    /// infinite input above it still passes), and is exactly `+0` at the bound and below it.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp`].
    pub fn clamp_min(&self, min: impl Into<ClampScalar>) -> Result<Self, TensorError> {
        self.apply_clamp(Clamp::at_least(min))
    }

    /// Out-of-place upper bound alone, `min(x, max)` (`torch.clamp_max`); the mirror of
    /// [`Tensor::clamp_min`]: the derivative passes the gradient only strictly below the bound.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp`].
    pub fn clamp_max(&self, max: impl Into<ClampScalar>) -> Result<Self, TensorError> {
        self.apply_clamp(Clamp::at_most(max))
    }

    /// In-place [`Tensor::clamp_min`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp_`].
    pub fn clamp_min_(&mut self, min: impl Into<ClampScalar>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.clamp_min(min)?;
        self.commit_snapshot("clamp_min_", result)
    }

    /// In-place [`Tensor::clamp_max`]: writes the result into `self`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::clamp_`].
    pub fn clamp_max_(&mut self, max: impl Into<ClampScalar>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.clamp_max(max)?;
        self.commit_snapshot("clamp_max_", result)
    }
}
