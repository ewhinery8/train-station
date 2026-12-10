//! Derivative declaration trait, its type-erased vtable and catalog registration.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::higher::{self, HigherOrderVjp};
use crate::gradtrack::requested::{
    self, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp, SaveKind,
};
use crate::gradtrack::save_set::{SaveRequirements, SaveSet};
use crate::gradtrack::saved::{SavedOrigin, SavedValue};
use crate::gradtrack::view::view_vjp;
use crate::operation::Operation;
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Derivative declaration for a typed operation.
///
/// Complex cotangents use the conjugate-Wirtinger convention for the real loss
/// `Re(sum(conj(seed) * output))`. Thus multiplication contributes
/// `seed * conj(other)` to each input. Real inputs of mixed real/complex arithmetic
/// receive the real component of their complex cotangent through the cast adjoint.
/// Ordinary `backward` requires a real rank-0 output; complex outputs require an
/// explicit same-shape, same-dtype, same-device seed in `BackwardOptions`.
///
/// Only outputs with differentiable dtypes receive gradient identities. Output
/// cotangents use the full output ordinal order, including untracked siblings;
/// save origins keep those same ordinals. An absent sibling receives a zero
/// cotangent in its original shape, dtype and device.
pub trait Differentiation: Operation {
    /// Input and output values retained for the full VJP.
    const SAVE: SaveRequirements;
    /// Input ordinals that can receive gradient contributions.
    const EDGES: SaveSet;
    /// Selective save plan and VJP. `None` keeps the full [`Self::vjp`] contract.
    const REQUESTED: Option<RequestedDifferentiation<Self::Attributes>> = None;
    /// Whether `vjp_graph` implements a differentiable VJP over saved origins.
    const HIGHER_ORDER: bool = false;
    /// Differentiable formula. Unsupported rules must never silently detach.
    fn vjp_graph(
        _attributes: &Self::Attributes,
        _request: HigherOrderVjp<'_>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        Err(TensorError::new(
            ErrorKind::Gradient,
            "higher-order VJP is not supported",
        ))
    }

    /// Computes one cotangent per input in operand order from the declared saves.
    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        output_cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError>;
}

pub(crate) type VjpFn =
    fn(&dyn std::any::Any, &[SavedValue], &[Tensor]) -> Result<Vec<Tensor>, TensorError>;

/// Type-erased derivative entry bound on the frozen catalog.
#[derive(Clone, Copy)]
pub(crate) struct DifferentiationVTable {
    pub save: SaveRequirements,
    pub edges: SaveSet,
    pub vjp: VjpFn,
    pub can_defer: fn() -> bool,
    pub higher: Option<higher::HigherVjpFn>,
    pub requested_save: Option<requested::RequestedSaveFn>,
    pub requested_vjp: Option<requested::RequestedVjpFn>,
}

trait ErasedDifferentiation: Differentiation {
    const VTABLE: DifferentiationVTable;
}

impl<O: Differentiation> ErasedDifferentiation for O {
    const VTABLE: DifferentiationVTable = DifferentiationVTable {
        save: O::SAVE,
        edges: O::EDGES,
        vjp: vjp_adapter::<O>,
        can_defer: requested::can_defer::<O>,
        higher: if O::HIGHER_ORDER {
            Some(higher::adapter::<O>)
        } else {
            None
        },
        requested_save: requested_save_fn::<O>(),
        requested_vjp: requested_vjp_fn::<O>(),
    };
}

impl DifferentiationVTable {
    pub const fn of<O: Differentiation>() -> &'static Self {
        &<O as ErasedDifferentiation>::VTABLE
    }

    pub const fn view() -> &'static Self {
        const VIEW: DifferentiationVTable = DifferentiationVTable {
            save: SaveRequirements::new(SaveSet::none(1), SaveSet::none(1)),
            edges: SaveSet::all(1),
            vjp: view_vjp,
            can_defer: || false,
            higher: Some(higher::view),
            requested_save: None,
            requested_vjp: None,
        };
        &VIEW
    }
}

const fn requested_save_fn<O: Differentiation>() -> Option<requested::RequestedSaveFn> {
    if O::REQUESTED.is_some() {
        Some(requested_save_adapter::<O>)
    } else {
        None
    }
}

const fn requested_vjp_fn<O: Differentiation>() -> Option<requested::RequestedVjpFn> {
    if O::REQUESTED.is_some() {
        Some(requested_vjp_adapter::<O>)
    } else {
        None
    }
}

fn requested_save_adapter<O: Differentiation>(
    attributes: &dyn std::any::Any,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    let attributes = attributes
        .downcast_ref::<O::Attributes>()
        .expect("registered derivative attribute type");
    let requested = O::REQUESTED.expect("requested save is registered");
    (requested.save)(attributes, demand, origin)
}

fn requested_vjp_adapter<O: Differentiation>(
    attributes: &dyn std::any::Any,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let attributes = attributes
        .downcast_ref::<O::Attributes>()
        .expect("registered derivative attribute type");
    let requested = O::REQUESTED.expect("requested vjp is registered");
    (requested.vjp)(attributes, request)
}

fn vjp_adapter<O: Differentiation>(
    attributes: &dyn std::any::Any,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let attributes = attributes
        .downcast_ref::<O::Attributes>()
        .expect("registered derivative attribute type");
    O::vjp(attributes, saved, cotangents)
}

impl RuntimeBuilder {
    /// Binds a typed VJP to a previously registered operation.
    pub fn register_differentiation<O: Differentiation>(&mut self) -> Result<(), TensorError> {
        let Some(operation) = self
            .operations
            .iter_mut()
            .find(|operation| operation.operation_type() == std::any::TypeId::of::<O>())
        else {
            return Err(TensorError::catalog("operation is not registered"));
        };

        if operation.differentiation().is_some()
            || O::SAVE.inputs.len() != O::EDGES.len()
            || !operation.input_arity().permits(O::EDGES.len())
            || O::SAVE.outputs.len() != operation.aliases().len()
        {
            return Err(TensorError::catalog(
                "duplicate or inconsistent derivative declaration",
            ));
        }

        operation.set_differentiation(Some(DifferentiationVTable::of::<O>()));
        Ok(())
    }
}
