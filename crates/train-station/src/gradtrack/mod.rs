//! Automatic differentiation.
//!
//! Gradient-mode controls ([`no_grad`], [`GradGuard`]), options for [`Tensor::backward`] and
//! [`Tensor::gradients`], and the contracts that differentiable operations implement
//! ([`Differentiation`], [`SaveRequirements`], [`GradientWork`]).
//!
//! [`Tensor::backward`]: crate::Tensor::backward
//! [`Tensor::gradients`]: crate::Tensor::gradients

mod backhaul;
#[cfg(feature = "validation")]
pub(crate) use backhaul::with_indexed_nodes;
pub(crate) mod deferred;
mod differentiation;
mod graph;
pub(crate) mod higher;
mod item;
mod mode;
mod mutation;
mod recording;
pub(crate) mod requested;
mod save_set;
pub(crate) mod saved;
mod sparse;
mod tensor_api;
mod view;
mod view_save;
mod work;
mod zero;

pub use differentiation::Differentiation;
pub use higher::{GradientOptions, HigherOrderVjp};
pub use mode::{GradGuard, enable_grad, is_grad_enabled, no_grad, set_grad_enabled};
pub use requested::{
    InputGradient, RequestedDifferentiation, RequestedInputs, RequestedOrdinals, RequestedVjp,
    SaveKind,
};
pub use save_set::{SaveRequirements, SaveSet};
pub use saved::{SavedOrigin, SavedOriginKind, SavedValue};
pub use tensor_api::BackwardOptions;
pub use work::{GradientBatch, GradientMerge, GradientWork};

pub(crate) use crate::ops::shared::sum::adjoint::{
    sum_to, sum_to_div, sum_to_div_right, sum_to_mul, sum_to_neg,
};
pub(crate) use differentiation::DifferentiationVTable;
pub(crate) use graph::{TrackRef, record_composite};
pub(crate) use item::{item_save, parent_track, record_item};
pub(crate) use mode::{dark_territory, is_highball};
pub(crate) use mutation::{BlueFlag, pilot, rebind_tracked};
pub(crate) use recording::{record_operation, record_view};
pub(crate) use saved::SavedAttributes;
pub(crate) use sparse::deferred_sum;
pub(crate) use view_save::{ItemPosition, ItemSave, ViewOp, ViewSave, scatter_slice};
pub(crate) use zero::zeros_like_shape;

#[cfg(test)]
mod tests;
