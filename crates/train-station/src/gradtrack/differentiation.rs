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

/// Derivative declaration (VJP) for a typed [`Operation`].
///
/// Register an implementation with [`RuntimeBuilder::register_differentiation`].
///
/// Complex cotangents use the conjugate-Wirtinger convention for the real loss
/// `Re(sum(conj(seed) * output))`; multiplication, for example, contributes `seed * conj(other)` to
/// each input. Real inputs of mixed real/complex arithmetic receive the real component of their
/// complex cotangent. Ordinary `backward` requires a real rank-0 output; a complex output requires
/// an explicit seed in [`BackwardOptions`](crate::BackwardOptions) with the output's shape, dtype
/// and device.
///
/// Only outputs with differentiable dtypes receive gradient identities. Output cotangents
/// use the full output ordinal order, including untracked siblings, and save origins keep the
/// same ordinals. An absent sibling receives a zero cotangent in its original shape, dtype
/// and device.
pub trait Differentiation: Operation {
    /// Input and output values retained for [`Self::vjp`].
    const SAVE: SaveRequirements;
    /// Input ordinals that can receive gradient contributions.
    const EDGES: SaveSet;
    /// Selective save plan and VJP; `None` uses the full [`Self::vjp`] with [`Self::SAVE`].
    const REQUESTED: Option<RequestedDifferentiation<Self::Attributes>> = None;
    /// Whether [`Self::vjp_graph`] implements a differentiable VJP over saved origins.
    const HIGHER_ORDER: bool = false;
    /// Differentiable VJP over saved origins, used when a pass records a gradient graph
    /// ([`GradientOptions::with_create_graph`](crate::GradientOptions::with_create_graph)).
    ///
    /// A rule that cannot be differentiated must return an error rather than silently detach;
    /// the default returns [`ErrorKind::Gradient`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] by default, or as the formula reports.
    fn vjp_graph(
        _attributes: &Self::Attributes,
        _request: HigherOrderVjp<'_>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        Err(TensorError::new(
            ErrorKind::Gradient,
            "higher-order VJP is not supported",
        ))
    }

    /// Computes one cotangent per input, in operand order, from the saved values.
    ///
    /// `output_cotangents` holds one cotangent per output in output ordinal order.
    ///
    /// # Errors
    ///
    /// As the formula reports; typically [`ErrorKind::Gradient`] or the errors of the
    /// tensor operations it uses.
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
    /// Binds the VJP of `O` to the previously registered operation `O`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if `O` is not registered, already has a derivative, or its
    /// declared saves and edges do not match the operation's input and output arity.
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
