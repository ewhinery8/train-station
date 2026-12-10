//! `cast` for every pair of built-in dtypes except the F32/F64 pair, which keeps its own
//! directional operations.
//!
//! One operation serves the remaining numeric cells: the target dtype and [`CastMode`] travel as the
//! packed [`CastPlan`] attribute and the kernel looks the pair up in [`super::table`]. The
//! floating result has an edge back to a floating source dtype. Integer and Bool
//! destinations are detached; integer sources carry no gradient.

use super::numeric_kernel::NumericCastKernel;
use crate::dtype::{DtypeIdentity, NUMERIC_DTYPES, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::cast::mode::{CastMode, CastPlan};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, detached_vjp};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

const CAST: OperationIdentity = OperationIdentity {
    name: "cast",
    version: "1.0.0",
};

/// Converts elementwise to the plan's dtype under its mode, into a fresh packed tensor.
/// The attribute is the packed [`CastPlan`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct NumericCast {
    plan: usize,
}

impl NumericCast {
    #[inline]
    pub(crate) const fn new(plan: CastPlan) -> Self {
        Self { plan: plan.pack() }
    }
}

impl Operation for NumericCast {
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
    type Attributes = usize;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.plan
    }

    fn infer(
        plan: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "cast requires one input",
            ));
        };

        let target = CastPlan::unpack(*plan).target.dtype();
        if input.dtype == target.identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "cast needs two different dtypes",
            ));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            target.identity(),
            Layout::from_shape(input.shape(), target.element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(plan: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(plan.to_le_bytes()))
    }
}

impl Differentiation for NumericCast {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const HIGHER_ORDER: bool = true;

    fn vjp_graph(
        attributes: &Self::Attributes,
        request: crate::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::InputGradient>, TensorError> {
        crate::gradtrack::higher::linear_formula::<Self>(attributes, request)
    }

    fn vjp(
        _plan: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let source = NumericKind::from_identity(saved[0].dtype()).expect("built-in cast source");
        if source.dtype().caps().is_differentiable() {
            Ok(vec![cotangents[0].cast(source.dtype())?])
        } else {
            detached_vjp(saved, cotangents)
        }
    }
}

/// Cast-table entry of every numeric cell: converts `tensor` to the built-in dtype `to`.
fn apply_numeric(
    tensor: &Tensor,
    to: DtypeIdentity,
    mode: CastMode,
) -> Result<Tensor, TensorError> {
    let target = NumericKind::from_identity(to).expect("numeric cast cells name built-in dtypes");
    let _guard = (!target.dtype().caps().is_differentiable()).then(crate::gradtrack::no_grad);
    tensor.apply(NumericCast::new(CastPlan { target, mode }))
}

/// Registers the operation, its portable kernel and the numeric cast cells.
pub(in crate::ops::cast) fn install_numeric_cast(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    builder.register_operation::<NumericCast>(OperationSpec {
        identity: CAST,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        CAST,
        ("cast_cpu_portable", "1.0.0"),
        (None, PrioritySlot::F32),
        NumericCastKernel::<0>,
    )?;
    register_cpu_kernel(
        builder,
        CAST,
        ("cast_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        NumericCastKernel::<1>,
    )?;
    register_cpu_kernel(
        builder,
        CAST,
        ("cast_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        NumericCastKernel::<2>,
    )?;

    builder.register_differentiation::<NumericCast>()?;

    for source in NumericKind::ALL {
        for target in NumericKind::ALL {
            let floats = matches!(source, NumericKind::F32 | NumericKind::F64)
                && matches!(target, NumericKind::F32 | NumericKind::F64);
            if source != target && !floats {
                builder.register_cast_rule(
                    (source.dtype().identity(), target.dtype().identity()),
                    apply_numeric,
                )?;
            }
        }
    }

    Ok(())
}
