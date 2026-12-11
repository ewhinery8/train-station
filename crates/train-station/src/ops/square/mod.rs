//! Out-of-place unary square. Matches `torch.square` / `square.native`.

use crate::dtype::{BOOL_DTYPE, DtypeIdentity, I64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::broadcast::infer_float_unary;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::predicate::{
    ARITHMETIC_DTYPES, CPU_DEVICES, REAL_FLOAT_SIGNED_INT_DTYPES, unit_attrs,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Out-of-place elementwise square (`torch.square`).
///
/// A Bool input gives an I64 result, as in PyTorch. Applied through [`Tensor::square`] and
/// [`Tensor::square_`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Square;

pub use kernels::cpu::{
    SquareCpuAvx2Kernel, SquareCpuAvx512Kernel, SquareCpuScalarKernel, SquareCpuSseKernel,
};
pub use kernels::int::{SquareIntCpuAvx2Kernel, SquareIntCpuPortableKernel, SquareIntCpuSseKernel};

pub use kernels::f64::{
    SquareF64CpuAvx2Kernel, SquareF64CpuAvx512Kernel, SquareF64CpuScalarKernel,
    SquareF64CpuSseKernel,
};

pub(super) const SQUARE: OperationIdentity = OperationIdentity {
    name: "square",
    version: "1.0.0",
};

/// The complex and real floating dtypes and the integers `square` accepts (a Bool is cast to
/// `i64` first).
const SQUARE_DTYPES: &[DtypeIdentity] = &SQUARE_DTYPE_LIST;

const SQUARE_DTYPE_LIST: [DtypeIdentity; 11] = [
    ARITHMETIC_DTYPES[0],
    ARITHMETIC_DTYPES[1],
    ARITHMETIC_DTYPES[2],
    ARITHMETIC_DTYPES[3],
    ARITHMETIC_DTYPES[4],
    ARITHMETIC_DTYPES[5],
    REAL_FLOAT_SIGNED_INT_DTYPES[4],
    REAL_FLOAT_SIGNED_INT_DTYPES[5],
    REAL_FLOAT_SIGNED_INT_DTYPES[6],
    REAL_FLOAT_SIGNED_INT_DTYPES[7],
    REAL_FLOAT_SIGNED_INT_DTYPES[8],
];

impl Operation for Square {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        match inputs {
            [input] if IntLane::of(input.dtype).is_some() => infer_integer_square(input),
            _ => infer_float_unary("square", inputs),
        }
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

/// An integer square keeps its dtype; only the dtypes LibTorch accepts reach a kernel.
#[cold]
#[inline(never)]
fn infer_integer_square(input: &TensorSpec<&Layout>) -> Result<InferredOutputs, TensorError> {
    let Some(dtype) = IntLane::of(input.dtype)
        .filter(|_| REAL_FLOAT_SIGNED_INT_DTYPES.contains(&input.dtype))
        .map(IntLane::dtype)
    else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "square requires a supported floating or integer dtype",
        ));
    };

    if input.device != crate::runtime::CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "square requires cpu"));
    }

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        Layout::from_shape(input.shape(), dtype.element_stride())?,
        crate::runtime::CPU_DEVICE,
    )))
}

impl Differentiation for Square {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        request.map(|_ordinal| {
            let input = request.tensor(crate::SavedOrigin::input(0))?;
            gy.mul(&crate::gradtrack::higher::conjugate(&input.add(&input)?)?)
        })
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "square cotangent is missing"))?;

        let input = saved[0].tensor()?;
        if gy.dtype().caps().complex {
            return Ok(vec![crate::ops::shared::complex::map::apply(
                gy,
                &[&input],
                7,
            )?]);
        }

        Ok(vec![binary_vjp_dtyped(
            kernels::cpu::SquareVjpBody,
            gy,
            &input,
        )?])
    }
}

pub(crate) fn install_square(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Square>(OperationSpec {
        identity: SQUARE,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(SQUARE_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    kernels::cpu::install_kernels(builder)?;
    kernels::f64::install_kernels(builder)?;
    kernels::int::install_int_kernels(builder)?;
    crate::ops::shared::complex::install::<4>(builder, SQUARE, "square_complex_cpu")?;
    builder.register_differentiation::<Square>()
}

impl Tensor {
    /// Out-of-place elementwise square (`torch.square`).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for an unsupported dtype; [`ErrorKind::Device`] for a non-CPU tensor.
    pub fn square(&self) -> Result<Self, TensorError> {
        if self.dtype().identity() == BOOL_DTYPE.identity() {
            // LibTorch gives a Bool square the `i64` dtype (`pow(x, 2)` promotes a Bool).
            return self.cast(&I64_DTYPE)?.apply(Square);
        }
        self.apply(Square)
    }

    /// In-place [`Tensor::square`]: writes the result into `self`.
    ///
    /// A Bool `self` is refused, because its square is I64.
    ///
    /// # Errors
    ///
    /// As [`Tensor::square`], plus [`ErrorKind::Dtype`] if the result does not have `self`'s dtype
    /// and [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is
    /// on. A failed call leaves `self` unchanged.
    pub fn square_(&mut self) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.square()?;
        self.commit_snapshot("square_", result)
    }
}

mod kernels;
#[cfg(test)]
mod tests;
