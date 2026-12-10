//! Complex `pow` adjoints.
//!
//! The formulas are ATen `pow_backward`, `pow_backward_self` and `pow_backward_exponent`:
//! `grad * conj(exponent * base^(exponent - 1))`, zero where the exponent is zero, and
//! `grad * conj(result * log(base))`, zero where the base is zero and the exponent is real
//! and non-negative. The forward result is recomputed with the same `cpow` the primal used,
//! so the factor matches that result. The gradient has the primal dtype.

use std::hash::{Hash, Hasher};

use crate::dtype::Complex;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::sum_to;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelDomain, KernelOutcome,
    KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::pow::kernels::complex::{
    COMPLEX_DTYPES, power, register, run_width, scalar_value, wrapped_scalar_power,
};
use crate::ops::shared::complex::math;
use crate::ops::shared::complex::{configurations, supports};
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::{ScalarRhs, Tensor};

const ADJOINT: OperationIdentity = OperationIdentity {
    name: "pow_complex_adjoint",
    version: "1.0.0",
};

/// `exponent - 1` as `sub(exponent, 1)` evaluates it: `exponent + (-1) * 1` in complex arithmetic.
#[inline(always)]
fn decrement<C: Complex>(exponent: C) -> C {
    exponent + C::from_parts(-1.0, 0.0) * C::from_parts(1.0, 0.0)
}

/// `where(exponent == 0, 0, seed * conj(exponent * base^(exponent - 1)))`.
pub(in crate::ops::pow) fn base_tangent<C: Complex>(seed: C, base: C, exponent: C) -> C {
    if exponent == C::ZERO {
        return C::ZERO;
    }

    seed * (exponent * power(base, decrement(exponent))).conj()
}

/// `seed * where(base == 0 and exponent is real and non-negative, 0, conj(result * log(base)))`.
pub(in crate::ops::pow) fn exponent_tangent<C: Complex>(seed: C, base: C, exponent: C) -> C {
    let (real, imaginary) = exponent.parts();
    let masked = base == C::ZERO && imaginary == 0.0 && real >= 0.0;

    let factor = if masked {
        C::ZERO
    } else {
        (power(base, exponent) * math::log(base)).conj()
    };

    seed * factor
}

/// `zeros` for exponent 0, else `seed * conj(exponent * base^(exponent - 1))` of the scalar
/// overload, the exponent a complex scalar `(e, 0)` of the tensor's component width.
fn scalar_tangent_body<C: Complex>(seed: C, base: C, exponent: ScalarRhs) -> C {
    let value = scalar_value::<C>(exponent);

    if scalar_value::<crate::dtype::C128>(exponent) == crate::dtype::C128::ZERO {
        return C::ZERO;
    }

    let decremented = match exponent {
        ScalarRhs::C64(real, imaginary) => ScalarRhs::C128(
            (f64::from(f32::from_bits(real)) - 1.0).to_bits(),
            f64::from(f32::from_bits(imaginary)).to_bits(),
        ),
        ScalarRhs::C128(real, imaginary) => {
            ScalarRhs::C128((f64::from_bits(real) - 1.0).to_bits(), imaginary)
        }
        _ => ScalarRhs::F64((exponent.real_f64() - 1.0).to_bits()),
    };

    seed * (value * wrapped_scalar_power(base, decremented)).conj()
}

/// Which adjoint [`PowComplexAdjoint`] evaluates.
#[derive(Clone, Copy, Debug)]
pub(in crate::ops::pow) enum Adjoint {
    /// The base cotangent of `pow`, from `(seed, base, exponent)`.
    Base,
    /// The exponent cotangent of `pow`, from `(seed, base, exponent)`.
    Exponent,
    /// The base cotangent of `pow_scalar` with this exponent, from `(seed, base)`.
    Scalar(ScalarRhs),
}

impl PartialEq for Adjoint {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Base, Self::Base) | (Self::Exponent, Self::Exponent) => true,
            (Self::Scalar(left), Self::Scalar(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for Adjoint {}

impl Hash for Adjoint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Base => 0u8.hash(state),
            Self::Exponent => 1u8.hash(state),
            Self::Scalar(exponent) => {
                2u8.hash(state);
                exponent.hash(state);
            }
        }
    }
}

impl Adjoint {
    const fn operands(self) -> usize {
        match self {
            Self::Base | Self::Exponent => 3,
            Self::Scalar(_) => 2,
        }
    }
}

/// Internal elementwise adjoint of complex `pow` at the cotangent's shape; every operand is
/// already expanded to that shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::pow) struct PowComplexAdjoint {
    adjoint: Adjoint,
}

impl Operation for PowComplexAdjoint {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Adjoint;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.adjoint
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != attributes.operands() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "complex pow adjoint has the wrong operand count",
            ));
        }

        let seed = &inputs[0];
        if !COMPLEX_DTYPES.contains(&seed.dtype)
            || inputs.iter().any(|spec| spec.dtype != seed.dtype)
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "complex pow adjoint requires one complex dtype",
            ));
        }
        if inputs.iter().any(|spec| spec.device != CPU_DEVICE) {
            return Err(TensorError::new(
                ErrorKind::Device,
                "complex pow adjoint requires cpu",
            ));
        }
        if inputs.iter().any(|spec| spec.shape() != seed.shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "complex pow adjoint operands must share the cotangent shape",
            ));
        }

        let layout = Layout::from_shape(seed.shape(), seed.layout.element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            seed.dtype, layout, CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(match attributes {
            Adjoint::Base => OperationKey::new([0u8]),
            Adjoint::Exponent => OperationKey::new([1u8]),
            Adjoint::Scalar(exponent) => crate::ops::pow::scalar_key(*exponent),
        })
    }
}

/// The adjoint kernel of complex `pow`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowComplexAdjointCpuKernel;

// SAFETY: `supports` admits native complex operands of the output's shape and an exclusive
// packed output; ranked writes are disjoint and all ranks join before return.
unsafe impl Kernel for PowComplexAdjointCpuKernel {
    type Attributes = Adjoint;
    const DOMAIN: KernelDomain = KernelDomain::Complex;

    fn supports(&self, adjoint: &Adjoint, signature: KernelSignature<'_>) -> bool {
        supports(signature, adjoint.operands())
            && signature
                .inputs
                .iter()
                .all(|input| input.shape() == signature.outputs[0].shape())
    }

    fn configurations(&self, _: &Adjoint, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, 80)
    }

    fn run(
        &self,
        adjoint: &Adjoint,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        match *adjoint {
            Adjoint::Base => run_width!(&mut call, 3, |[seed, base, exponent]| base_tangent(
                seed, base, exponent
            )),
            Adjoint::Exponent => {
                run_width!(&mut call, 3, |[seed, base, exponent]| exponent_tangent(
                    seed, base, exponent
                ))
            }
            Adjoint::Scalar(exponent) => {
                run_width!(&mut call, 2, |[seed, base]| scalar_tangent_body(
                    seed, base, exponent
                ))
            }
        }
    }
}

/// The base (`ordinal` 0) or exponent (1) cotangent of `pow` at the cotangent's shape.
pub(in crate::ops::pow) fn tangent(
    seed: &Tensor,
    operands: [&Tensor; 2],
    ordinal: usize,
) -> Result<Tensor, TensorError> {
    let [base, exponent] = operands;
    let base = base.expand(seed.shape())?;
    let exponent = exponent.expand(seed.shape())?;

    let adjoint = if ordinal == 0 {
        Adjoint::Base
    } else {
        Adjoint::Exponent
    };

    seed.apply_inputs(PowComplexAdjoint { adjoint }, &[&base, &exponent])
}

/// Both cotangents of `pow`, reduced to the operands' shapes.
pub(in crate::ops::pow) fn tangents(
    seed: &Tensor,
    base: &Tensor,
    exponent: &Tensor,
) -> Result<Vec<Tensor>, TensorError> {
    let (base_gradient, exponent_gradient) =
        crate::ops::pow::fused::complex_slots(seed, base, exponent)?;

    Ok(vec![
        sum_to(&base_gradient, base.shape())?,
        sum_to(&exponent_gradient, exponent.shape())?,
    ])
}

/// The base cotangent of `pow_scalar`, the input's own shape.
pub(in crate::ops::pow) fn scalar_tangent(
    seed: &Tensor,
    base: &Tensor,
    exponent: ScalarRhs,
) -> Result<Tensor, TensorError> {
    seed.apply_inputs(
        PowComplexAdjoint {
            adjoint: Adjoint::Scalar(exponent),
        },
        &[base],
    )
}

/// Registers the internal complex adjoint operation and its kernel.
pub(in crate::ops::pow) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<PowComplexAdjoint>(OperationSpec {
        identity: ADJOINT,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(COMPLEX_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    register(
        builder,
        (ADJOINT, "pow_complex_adjoint_cpu"),
        PowComplexAdjointCpuKernel,
    )
}
