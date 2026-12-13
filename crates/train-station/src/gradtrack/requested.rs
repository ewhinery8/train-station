//! Optional requested-input derivative contract: demand is the recorded input ordinals, and
//! saves are addressed by [`SavedOrigin`] rather than by position.

use std::iter::FusedIterator;

use crate::consist::Consist;
use crate::error::TensorError;
use crate::tensor::Tensor;

use crate::gradtrack::{
    graph::Coupler,
    saved::{SavedOrigin, SavedValue},
};

/// What a [`RequestedDifferentiation`] save plan keeps for one [`SavedOrigin`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SaveKind {
    /// Keeps nothing for this origin. A requested input still keeps its layout.
    None,
    /// Keeps shape and view metadata, no element buffer.
    Layout,
    /// Keeps the element buffer and its layout.
    Tensor,
}

/// One input cotangent tagged with the operand ordinal it updates, returned by a VJP.
pub struct InputGradient {
    /// Original input ordinal receiving the contribution.
    pub input_ordinal: usize,
    /// Cotangent matching that input's shape, dtype and device.
    pub gradient: Tensor,
}

/// The input ordinals for which a VJP must produce a gradient.
#[derive(Clone, Copy)]
pub struct RequestedInputs<'a> {
    storage: Demand<'a>,
}

#[derive(Clone, Copy)]
enum Demand<'a> {
    Edges(&'a [Coupler]),
    Ordinals(&'a [usize]),
}

/// Demanded inputs, saved values and output cotangents for one [`RequestedDifferentiation`]
/// VJP call.
#[derive(Clone, Copy)]
pub struct RequestedVjp<'a> {
    demand: RequestedInputs<'a>,
    saved: &'a [SavedValue],
    cotangents: &'a [Tensor],
}

/// Selective save plan and VJP of a [`Differentiation`](crate::gradtrack::Differentiation), set
/// through [`Differentiation::REQUESTED`](crate::gradtrack::Differentiation::REQUESTED).
///
/// The VJP computes gradients only for the demanded inputs, and the save plan keeps only what
/// they need. It stores no attributes and no tensors.
pub struct RequestedDifferentiation<A> {
    /// Chooses what to keep for each origin, given the demanded inputs.
    pub save: for<'a> fn(&'a A, RequestedInputs<'a>, SavedOrigin) -> SaveKind,
    /// Computes one contribution per demanded input, in increasing input order.
    pub vjp: for<'a> fn(&'a A, RequestedVjp<'a>) -> Result<Vec<InputGradient>, TensorError>,
}

impl<A> Copy for RequestedDifferentiation<A> {}

impl<A> Clone for RequestedDifferentiation<A> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Iterator over the demanded input ordinals, in increasing input order, from
/// [`RequestedInputs::ordinals`].
#[derive(Clone, Copy)]
pub struct RequestedOrdinals<'a> {
    demand: RequestedInputs<'a>,
    index: usize,
}

pub(crate) type RequestedSaveFn =
    for<'a> fn(&'a dyn std::any::Any, RequestedInputs<'a>, SavedOrigin) -> SaveKind;

pub(crate) type RequestedVjpFn =
    for<'a> fn(&'a dyn std::any::Any, RequestedVjp<'a>) -> Result<Vec<InputGradient>, TensorError>;

impl<'a> RequestedInputs<'a> {
    #[inline]
    pub(crate) const fn from_edges(edges: &'a [Coupler]) -> Self {
        Self {
            storage: Demand::Edges(edges),
        }
    }

    #[inline]
    pub(crate) const fn from_ordinals(ordinals: &'a [usize]) -> Self {
        Self {
            storage: Demand::Ordinals(ordinals),
        }
    }

    #[inline]
    const fn ordinal(self, index: usize) -> usize {
        match self.storage {
            Demand::Edges(edges) => edges[index].input_ordinal(),
            Demand::Ordinals(ordinals) => ordinals[index],
        }
    }

    #[inline]
    /// Number of requested input ordinals.
    pub const fn len(self) -> usize {
        match self.storage {
            Demand::Edges(edges) => edges.len(),
            Demand::Ordinals(ordinals) => ordinals.len(),
        }
    }

    #[inline]
    /// Whether no input contribution is requested.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    /// Whether the original input ordinal is requested.
    pub const fn contains(self, ordinal: usize) -> bool {
        let mut index = 0;
        while index < self.len() {
            if self.ordinal(index) == ordinal {
                return true;
            }
            index += 1;
        }
        false
    }

    #[inline]
    /// Iterates requested ordinals in increasing input order.
    pub const fn ordinals(self) -> RequestedOrdinals<'a> {
        RequestedOrdinals {
            demand: self,
            index: 0,
        }
    }
}

impl<'a> RequestedVjp<'a> {
    #[inline]
    pub(crate) const fn new(
        demand: RequestedInputs<'a>,
        saved: &'a [SavedValue],
        cotangents: &'a [Tensor],
    ) -> Self {
        Self {
            demand,
            saved,
            cotangents,
        }
    }

    #[inline]
    /// Input ordinals whose gradient contributions are requested.
    pub const fn demand(self) -> RequestedInputs<'a> {
        self.demand
    }

    #[inline]
    /// Output cotangents in the original output ordinal order.
    pub const fn cotangents(self) -> &'a [Tensor] {
        self.cotangents
    }

    /// Saved origins in recording order, for linear scans by variadic adjoints.
    #[inline]
    pub(crate) const fn saves(self) -> &'a [SavedValue] {
        self.saved
    }

    /// Returns the save recorded for `origin`, if the save plan kept one.
    #[inline]
    pub fn saved(self, origin: SavedOrigin) -> Option<&'a SavedValue> {
        let mut index = 0;
        while index < self.saved.len() {
            if self.saved[index].origin() == origin {
                return Some(&self.saved[index]);
            }
            index += 1;
        }
        None
    }
}

impl Iterator for RequestedOrdinals<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.index == self.demand.len() {
            return None;
        }

        let ordinal = self.demand.ordinal(self.index);
        self.index += 1;
        Some(ordinal)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.demand.len() - self.index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for RequestedOrdinals<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.demand.len() - self.index
    }
}

impl FusedIterator for RequestedOrdinals<'_> {}

pub(super) fn collect_requested(
    plan: (RequestedSaveFn, &dyn std::any::Any),
    edges: &[Coupler],
    operands: (&[&Tensor], &[Tensor]),
) -> Consist<SavedValue> {
    let (save, attributes) = plan;
    let (inputs, outputs) = operands;
    let demand = RequestedInputs::from_edges(edges);

    inputs
        .iter()
        .enumerate()
        .filter_map(|(index, input)| {
            let origin = SavedOrigin::input(index);
            let mut kind = save(attributes, demand, origin);
            if kind == SaveKind::None && demand.contains(index) {
                kind = SaveKind::Layout;
            }
            retain(kind, input, origin)
        })
        .chain(outputs.iter().enumerate().filter_map(|(index, output)| {
            let origin = SavedOrigin::output(index);
            retain(save(attributes, demand, origin), output, origin)
        }))
        .collect()
}

fn retain(kind: SaveKind, tensor: &Tensor, origin: SavedOrigin) -> Option<SavedValue> {
    match kind {
        SaveKind::None => None,
        SaveKind::Layout => Some(
            SavedValue::from_layout(tensor.layout().clone(), origin, tensor.dtype().identity())
                .with_device(tensor.device().id()),
        ),
        SaveKind::Tensor => Some(SavedValue::from_value(tensor.value(), origin)),
    }
}

pub(super) fn bind_requested(
    plan: (RequestedVjpFn, &dyn std::any::Any),
    edges: &[Coupler],
    captured: (&[SavedValue], &[Tensor]),
) -> Result<Consist<Tensor>, TensorError> {
    bind_demand(plan, RequestedInputs::from_edges(edges), captured)
}

pub(crate) fn bind_demand(
    plan: (RequestedVjpFn, &dyn std::any::Any),
    demand: RequestedInputs<'_>,
    captured: (&[SavedValue], &[Tensor]),
) -> Result<Consist<Tensor>, TensorError> {
    let (vjp, attributes) = plan;
    let (saved, cotangents) = captured;
    let request = RequestedVjp::new(demand, saved, cotangents);
    let gradients = vjp(attributes, request)?;

    if gradients.len() != demand.len() {
        return Err(TensorError::gradient(
            "requested gradient count does not match demand",
        ));
    }

    let owner = cotangents
        .first()
        .ok_or_else(|| TensorError::gradient("output cotangent is missing"))?;

    let mut parts = Vec::with_capacity(demand.len());
    let mut cursor = 0;
    for (ordinal, input) in demand.ordinals().zip(gradients) {
        if input.input_ordinal != ordinal {
            return Err(TensorError::gradient(
                "requested gradients are missing, duplicated, or out of order",
            ));
        }

        let origin = SavedOrigin::input(ordinal);
        let Some(saved) = super::backhaul::saved_input(saved, &mut cursor, origin.ordinal()) else {
            return Err(TensorError::gradient("requested input layout is missing"));
        };

        saved.validate_contribution(&input.gradient, owner)?;
        parts.push(input.gradient);
    }

    Ok(Consist::from_vec(parts))
}

// Only these audited numeric callbacks may see deferred cotangents. Requested saves
// alone make no purity promise about an external callback.
// Eligibility permits deferral; direct adjoint helpers can still realize their inputs.
// Before extending this list, prove purity, cotangent observation, first-failure and
// transactional publication, output consumption, and the separate higher-order path.
// A measured completed-backward and peak-storage saving is also required.
#[inline]
pub(super) fn can_defer<O: super::Differentiation>() -> bool {
    let identity = std::any::TypeId::of::<O>();
    identity == std::any::TypeId::of::<crate::ops::Add>()
        || identity == std::any::TypeId::of::<crate::ops::Mul>()
        || identity == std::any::TypeId::of::<crate::ops::Sub>()
        || identity == std::any::TypeId::of::<crate::ops::Div>()
}
