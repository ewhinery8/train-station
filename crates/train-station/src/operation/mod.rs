//! Generic operation authorship and frozen catalog descriptors.

mod apply;
mod attributes;
mod contract;
mod domain;
mod effects;
mod inference;
mod numerics;
mod promote;
mod registration;
pub mod shape;
#[cfg(test)]
mod tests;

pub(crate) use apply::apply_operation;
pub(crate) use apply::{
    apply_in_runtime, check_registered_inputs, describe_input_error, resolve_outputs,
};
pub(crate) use attributes::InvocationAttributes;
pub use contract::{FromTensors, Operation, OperationKey};
pub use domain::{
    Arity, DeviceDomain, DtypeDomain, OperationDomain, OperationSpec, Promotion, RankConstraint,
};
pub use effects::{EffectSet, FailureBehavior, FusionBarrier, OutputAlias};
pub use inference::{InferredOutputs, TensorSpec};
pub use numerics::Numerics;
pub use promote::CastOperation;
pub(crate) use promote::{CastRule, CastTable, PromotionRule, dense_tables, validate_promotions};
pub use registration::{CatalogOpId, OperationDescriptor, OperationIdentity};
