//! The detached-operation shell: a unit struct, its identity constant, and the `Operation` and
//! `Differentiation` impls of an operation whose result carries no gradient, and the registration
//! of such an operation whose kernels come from one installer.

use crate::dtype::DtypeIdentity;
use crate::error::TensorError;
use crate::gradtrack::Differentiation;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, OperationDomain,
    OperationIdentity, OperationSpec, OutputAlias, RankConstraint,
};
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::runtime::RuntimeBuilder;

/// What [`install_detached`] registers for one detached operation besides its spec constants.
pub(crate) struct DetachedInstall {
    pub identity: OperationIdentity,
    pub dtypes: &'static [DtypeIdentity],
    pub input_arity: Arity,
    pub install_kernels: fn(&mut RuntimeBuilder) -> Result<(), TensorError>,
}

/// Registers a detached operation: the operation spec (the given dtypes, the CPU devices, any
/// rank, pure, content-total, one fresh output; the fields `install_predicate` registers), then
/// the kernels `install_kernels` adds, then its differentiation, in that order.
///
/// # Errors
///
/// A registration error from the builder or from `install_kernels`.
#[inline]
pub(crate) fn install_detached<O: Differentiation<Attributes = ()>>(
    builder: &mut RuntimeBuilder,
    install: DetachedInstall,
) -> Result<(), TensorError> {
    builder.register_operation::<O>(OperationSpec {
        identity: install.identity,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(install.dtypes),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: install.input_arity,
        aliases: &[OutputAlias::Fresh],
    })?;

    (install.install_kernels)(builder)?;
    builder.register_differentiation::<O>()
}

/// `pub struct $op;`, `pub(super) const $identity`, `impl Operation for $op` and
/// `impl Differentiation for $op` of a nondifferentiable two-input operation.
///
/// Every generated name (`Eq`, `EQ`, `"eq"`) is written at the call site, so a text search for the
/// type finds its definition. The inference body is written `|inputs| expr` so the binding the
/// expression names is visible at the call site.
macro_rules! detached_operation {
    (
        $(#[$doc:meta])*
        struct $op:ident,
        identity: $identity:ident,
        name: $name:literal,
        $(promotion: $promotion:ident,)?
        save: $save:ident,
        edges: $edges:ident,
        infer: |$inputs:ident| $infer:expr
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $op;

        pub(super) const $identity: crate::operation::OperationIdentity =
            crate::operation::OperationIdentity {
                name: $name,
                version: "1.0.0",
            };

        impl crate::operation::Operation for $op {
            $(const PROMOTION: crate::operation::Promotion = crate::operation::Promotion::$promotion;)?
            const FAILURE: crate::operation::FailureBehavior =
                crate::operation::FailureBehavior::ContentTotal;
            type Attributes = ();
            type Output = crate::tensor::Tensor;

            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                crate::ops::shared::predicate::unit_attrs()
            }

            fn infer(
                _attributes: &Self::Attributes,
                $inputs: &[crate::operation::TensorSpec<&crate::layout::Layout>],
            ) -> Result<crate::operation::InferredOutputs, crate::error::TensorError> {
                $infer
            }

            fn key(_attributes: &Self::Attributes) -> Option<crate::operation::OperationKey> {
                Some(crate::operation::OperationKey::new([]))
            }
        }

        impl crate::gradtrack::Differentiation for $op {
            const SAVE: crate::gradtrack::SaveRequirements = $save;
            const EDGES: crate::gradtrack::SaveSet = $edges;

            fn vjp(
                _attributes: &Self::Attributes,
                saved: &[crate::gradtrack::SavedValue],
                cotangents: &[crate::tensor::Tensor],
            ) -> Result<Vec<crate::tensor::Tensor>, crate::error::TensorError> {
                crate::ops::shared::predicate::detached_vjp(saved, cotangents)
            }
        }
    };
}

pub(crate) use detached_operation;
