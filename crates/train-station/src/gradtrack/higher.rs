//! Functional gradient boundary and temporary reconstruction of saved origins.
use std::rc::Rc;

use crate::error::TensorError;
use crate::gradtrack::graph::{TrackNode, TrackRef};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedInputs, RequestedVjp, SavedOrigin, SavedOriginKind,
    SavedValue,
};
use crate::tensor::Tensor;

/// Seeds and recording policy for [`Tensor::gradients`].
#[derive(Clone, Debug, Default)]
pub struct GradientOptions {
    pub(crate) seeds: Option<Vec<Tensor>>,
    pub(crate) create_graph: bool,
}

impl GradientOptions {
    #[inline]
    /// Uses implicit unit seeds where valid and leaves derivative recording disabled.
    pub const fn new() -> Self {
        Self {
            seeds: None,
            create_graph: false,
        }
    }

    #[inline]
    /// Explicit output cotangents, or `None` for implicit unit seeds.
    pub fn seeds(&self) -> Option<&[Tensor]> {
        self.seeds.as_deref()
    }

    #[inline]
    /// Supplies one compatible cotangent for each output.
    pub fn with_seeds(mut self, seeds: Vec<Tensor>) -> Self {
        self.seeds = Some(seeds);
        self
    }

    #[inline]
    /// Whether the pass records a differentiable gradient graph.
    pub const fn create_graph(&self) -> bool {
        self.create_graph
    }

    #[inline]
    /// Selects derivative recording; every used VJP must support it.
    pub const fn with_create_graph(mut self, create_graph: bool) -> Self {
        self.create_graph = create_graph;
        self
    }
}

/// Invocation-local saved operands reconnected to their original gradient identities.
/// Reconstructed tensors are never stored back in the primal node.
#[derive(Clone, Copy)]
pub struct HigherOrderVjp<'a> {
    pub(super) node: &'a Rc<TrackNode>,
    pub(super) request: RequestedVjp<'a>,
}

pub(super) type HigherVjpFn =
    for<'a> fn(&dyn std::any::Any, HigherOrderVjp<'a>) -> Result<Vec<InputGradient>, TensorError>;

impl<'a> HigherOrderVjp<'a> {
    #[inline]
    /// Input ordinals whose gradient contributions are requested.
    pub const fn demand(self) -> RequestedInputs<'a> {
        self.request.demand()
    }

    #[inline]
    /// Output cotangents in the original output ordinal order.
    pub const fn cotangents(self) -> &'a [Tensor] {
        self.request.cotangents()
    }

    #[inline]
    /// Retained data or metadata for an origin, if the save plan kept it.
    pub fn saved(self, origin: SavedOrigin) -> Option<&'a SavedValue> {
        self.request.saved(origin)
    }

    /// Reconnect a data save to its original input edge or output ordinal.
    /// Metadata-only or omitted saves return a Gradient error.
    pub fn tensor(self, origin: SavedOrigin) -> Result<Tensor, TensorError> {
        let mut tensor = self
            .saved(origin)
            .ok_or_else(|| TensorError::gradient("higher-order save is missing"))?
            .tensor()?;

        let track = match origin.kind() {
            SavedOriginKind::Input => self
                .node
                .edges()
                .iter()
                .find(|edge| edge.input_ordinal() == origin.ordinal())
                .map(|edge| edge.track_ref()),
            SavedOriginKind::Output => Some(TrackRef::Node {
                node: Rc::clone(self.node),
                ordinal: origin.ordinal(),
            }),
        };

        tensor.set_track(track);
        Ok(tensor)
    }

    /// Original shape of a recorded input, including metadata-only saves.
    #[inline]
    pub fn input_shape(self, ordinal: usize) -> Result<&'a [usize], TensorError> {
        self.saved(SavedOrigin::input(ordinal))
            .map(|saved| saved.layout().shape())
            .ok_or_else(|| TensorError::gradient("higher-order input metadata is missing"))
    }

    /// Build contributions in requested operand order.
    pub fn map(
        self,
        mut formula: impl FnMut(usize) -> Result<Tensor, TensorError>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        self.demand()
            .ordinals()
            .map(|input_ordinal| {
                Ok(InputGradient {
                    input_ordinal,
                    gradient: formula(input_ordinal)?,
                })
            })
            .collect()
    }
}

pub(super) fn adapter<O: Differentiation>(
    attributes: &dyn std::any::Any,
    request: HigherOrderVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    O::vjp_graph(
        attributes
            .downcast_ref::<O::Attributes>()
            .expect("registered derivative attributes"),
        request,
    )
}

pub(super) fn view(
    attributes: &dyn std::any::Any,
    request: HigherOrderVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gradients = super::view::higher_view(
        attributes,
        request.node.pick_up(true)?.values(),
        request.cotangents(),
    )?;

    Ok(gradients
        .into_iter()
        .enumerate()
        .map(|(input_ordinal, gradient)| InputGradient {
            input_ordinal,
            gradient,
        })
        .collect())
}

/// Differentiable unbroadcast using the ordinary canonical reduction operations.
pub(crate) fn sum_to(source: &Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    if source.shape() == shape {
        return Ok(source.clone());
    }
    source.sum_to_size(shape)
}

impl Tensor {
    /// Return gradients in input order without modifying implicit gradient slots.
    /// Unused inputs return `None`. History is retained for subsequent functional passes.
    /// Nonscalar, complex or multiple outputs require one compatible explicit seed each.
    /// With `create_graph`, only explicitly declared differentiable VJPs are accepted.
    ///
    /// # Errors
    /// Seed shape/dtype/device/owner mismatches, stale or consumed history, and unsupported VJPs.
    pub fn gradients(
        outputs: &[&Tensor],
        inputs: &[&Tensor],
        options: GradientOptions,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        super::backhaul::gradients(outputs, inputs, options)
    }
}

pub(crate) fn negate(source: &Tensor) -> Result<Tensor, TensorError> {
    let mut result = super::sum_to_neg(source, source.shape())?;
    record_linear(source, &mut result, false);
    Ok(result)
}

pub(crate) fn conjugate(source: &Tensor) -> Result<Tensor, TensorError> {
    if !source.dtype().caps().complex {
        return Ok(source.clone());
    }
    let mut result = crate::ops::shared::complex::map::apply(source, &[], 9)?;
    record_linear(source, &mut result, true);
    Ok(result)
}

fn record_linear(source: &Tensor, result: &mut Tensor, conjugate: bool) {
    if !super::is_highball() {
        return;
    }
    let Some(track) = source.track() else {
        return;
    };
    static RULE: super::DifferentiationVTable = super::DifferentiationVTable {
        save: super::SaveRequirements::new(super::SaveSet::none(1), super::SaveSet::none(1)),
        edges: super::SaveSet::all(1),
        vjp: linear_vjp,
        can_defer: || false,
        requested_save: None,
        requested_vjp: None,
        higher: Some(linear_higher),
    };

    let node = TrackNode::new(
        (
            crate::consist::Consist::One([super::graph::Coupler::from_ref(track, 0)]),
            crate::consist::Consist::One([SavedValue::from_layout(
                source.layout().clone(),
                SavedOrigin::input(0),
                source.dtype().identity(),
            )
            .with_device(source.device().id())]),
            1,
        ),
        (&RULE, super::SavedAttributes::Word(usize::from(conjugate))),
        std::slice::from_ref(result),
    );

    result.set_track(Some(TrackRef::Node { node, ordinal: 0 }));
}

fn linear_vjp(
    attributes: &dyn std::any::Any,
    _: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let tag = attributes.downcast_ref::<usize>().expect("linear map tag");
    Ok(vec![if *tag == 1 {
        conjugate(&cotangents[0])?
    } else {
        negate(&cotangents[0])?
    }])
}

fn linear_higher(
    attributes: &dyn std::any::Any,
    request: HigherOrderVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    Ok(linear_vjp(attributes, &[], request.cotangents())?
        .into_iter()
        .enumerate()
        .map(|(input_ordinal, gradient)| InputGradient {
            input_ordinal,
            gradient,
        })
        .collect())
}

/// Rules whose existing VJP already consists exclusively of differentiable Tensor operations.
pub(crate) fn linear_formula<O: Differentiation>(
    attributes: &O::Attributes,
    request: HigherOrderVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let saved = request.node.pick_up(true)?;
    let parts = O::vjp(attributes, saved.values(), request.cotangents())?;

    Ok(parts
        .into_iter()
        .enumerate()
        .filter(|(ordinal, _)| request.demand().contains(*ordinal))
        .map(|(input_ordinal, gradient)| InputGradient {
            input_ordinal,
            gradient,
        })
        .collect())
}
