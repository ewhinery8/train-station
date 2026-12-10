//! Gradient graph: nodes, parent edges, and leaf slots.

#[cfg(test)]
use std::cell::Ref;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::consist::Consist;
use crate::error::{ErrorKind, TensorError};
use crate::execution::{DeferredOutput, Value};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

use crate::gradtrack::DifferentiationVTable;
use crate::gradtrack::saved::{
    SavedAttributes, SavedOrigin, SavedOriginKind, SavedState, SavedValue, pick_up,
};
use crate::gradtrack::view_save::ItemSave;

/// Stable leaf identity. Captured at `requires_grad` and kept across no-grad mutation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct LeafId(u64);

/// Per-leaf gradient slot: holds the current generation and the published gradient snapshot.
pub(crate) struct TrackSlot {
    leaf_id: LeafId,
    generation: Cell<u64>,
    grad: RefCell<Option<Rc<Value>>>,
}

/// Parent edge from a recorded node to a leaf or earlier node.
pub(crate) struct Coupler {
    parent: TrackParent,
    input_ordinal: usize,
    generation: u64,
}

/// Reverse-mode parent: a leaf slot or an earlier node's output.
pub(crate) enum TrackParent {
    Leaf(Rc<TrackSlot>),
    Node { node: Rc<TrackNode>, ordinal: usize },
}

/// Recorded node: parent edges, derivative rule, and consumable saved state.
pub(crate) struct TrackNode {
    edges: Consist<Coupler>,
    saved: RefCell<Option<SavedState>>,
    differentiation: &'static DifferentiationVTable,
    output_specs: Option<Box<[(Runtime, DeferredOutput)]>>,
    consumed: Cell<bool>,
    retained: RefCell<Consist<RetainedGradient>>,
    /// Inputs in the recorded call. The declared edge set may be longer when a
    /// trailing operand is optional, or when the mask covers every index.
    call_inputs: usize,
}

#[derive(Default)]
struct RetainedGradient {
    requested: bool,
    value: Option<Rc<Value>>,
}

/// Handle identity captured on a Tensor. Clones share this snapshot.
#[derive(Clone)]
pub(crate) enum TrackRef {
    Leaf {
        slot: Rc<TrackSlot>,
        generation: u64,
    },
    Node {
        node: Rc<TrackNode>,
        ordinal: usize,
    },
}

impl LeafId {
    #[inline]
    pub(crate) const fn raw(self) -> u64 {
        self.0
    }
}

impl TrackSlot {
    pub(crate) fn new(runtime: &Runtime) -> Rc<Self> {
        Rc::new(Self {
            leaf_id: LeafId(runtime.next_leaf_raw()),
            generation: Cell::new(0),
            grad: RefCell::new(None),
        })
    }

    #[inline]
    pub(crate) const fn leaf_id(&self) -> LeafId {
        self.leaf_id
    }

    #[inline]
    pub(crate) const fn generation(&self) -> u64 {
        self.generation.get()
    }

    pub(crate) fn bump(&self) {
        self.generation.set(self.generation.get() + 1);
    }

    pub(crate) fn clear_grad(&self) {
        *self.grad.borrow_mut() = None;
    }

    pub(crate) fn publish(&self, value: Rc<Value>) {
        value.pin_save();
        *self.grad.borrow_mut() = Some(value);
    }

    pub(crate) fn grad_value(&self) -> Option<Rc<Value>> {
        self.grad.borrow().clone()
    }
}

impl Coupler {
    pub(crate) fn from_ref(track: &TrackRef, input_ordinal: usize) -> Self {
        match track {
            TrackRef::Leaf { slot, generation } => Self {
                parent: TrackParent::Leaf(Rc::clone(slot)),
                input_ordinal,
                generation: *generation,
            },
            TrackRef::Node { node, ordinal } => Self {
                parent: TrackParent::Node {
                    node: Rc::clone(node),
                    ordinal: *ordinal,
                },
                input_ordinal,
                generation: 0,
            },
        }
    }

    #[inline]
    pub(crate) fn parent(&self) -> &TrackParent {
        &self.parent
    }

    /// The handle identity this edge was recorded from.
    pub(crate) fn track_ref(&self) -> TrackRef {
        match &self.parent {
            TrackParent::Leaf(slot) => TrackRef::Leaf {
                slot: Rc::clone(slot),
                generation: self.generation,
            },
            TrackParent::Node { node, ordinal } => TrackRef::Node {
                node: Rc::clone(node),
                ordinal: *ordinal,
            },
        }
    }

    #[inline]
    pub(crate) const fn input_ordinal(&self) -> usize {
        self.input_ordinal
    }

    #[inline]
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }
}

impl TrackNode {
    pub(crate) fn new(
        captures: (Consist<Coupler>, Consist<SavedValue>, usize),
        rule: (&'static DifferentiationVTable, SavedAttributes),
        outputs: &[Tensor],
    ) -> Rc<Self> {
        debug_assert!(
            captures
                .0
                .as_ref()
                .windows(2)
                .all(|pair| pair[0].input_ordinal() < pair[1].input_ordinal())
                && captures
                    .1
                    .as_ref()
                    .windows(2)
                    .all(|pair| save_precedes(pair[0].origin(), pair[1].origin())),
            "edges and saves are recorded in increasing input ordinal, inputs before outputs"
        );

        Rc::new(Self {
            edges: captures.0,
            saved: RefCell::new(Some(SavedState::new(captures.1, rule.1))),
            differentiation: rule.0,
            output_specs: (outputs.len() != 1).then(|| {
                outputs
                    .iter()
                    .map(|output| {
                        (
                            output.value().runtime().clone(),
                            DeferredOutput {
                                dtype: output.value().dtype(),
                                layout: output.layout().clone(),
                                device: *output.device(),
                            },
                        )
                    })
                    .collect()
            }),
            consumed: Cell::new(false),
            retained: RefCell::new(
                (0..outputs.len())
                    .map(|_| RetainedGradient::default())
                    .collect(),
            ),
            call_inputs: captures.2,
        })
    }

    #[inline]
    pub(crate) fn edges(&self) -> &[Coupler] {
        self.edges.as_ref()
    }

    #[inline]
    pub(crate) fn differentiation(&self) -> &'static super::DifferentiationVTable {
        self.differentiation
    }

    /// Demand and save plan for a later training cache. Reads edges and retained saves.
    #[cfg(test)]
    #[inline]
    pub(crate) fn demand_save_identity(&self) -> DemandSaveView<'_> {
        DemandSaveView {
            edges: self.edges.as_ref(),
            saved: self.saved.borrow(),
        }
    }

    #[inline]
    pub(crate) fn output_arity(&self) -> usize {
        self.output_specs.as_ref().map_or(1, |specs| specs.len())
    }

    #[inline]
    pub(crate) const fn consumed(&self) -> bool {
        self.consumed.get()
    }

    pub(crate) fn retain_grad_requested(&self, ordinal: usize) -> bool {
        self.retained.borrow().as_ref()[ordinal].requested
    }

    pub(crate) fn request_retain_grad(&self, ordinal: usize) {
        self.retained.borrow_mut().as_mut()[ordinal].requested = true;
    }

    pub(crate) fn zero_cotangent(&self, ordinal: usize) -> Result<Tensor, TensorError> {
        let (runtime, spec) = &self.output_specs.as_ref().expect("missing sibling output")[ordinal];
        super::zero::zeros_for(runtime, spec.layout.shape(), (spec.dtype, spec.device))
    }

    #[inline]
    pub(crate) const fn input_arity(&self) -> usize {
        self.call_inputs
    }

    /// The iterator-item save of a one-edge item node; `None` for any other node or once consumed.
    pub(crate) fn item_save(&self) -> Option<ItemSave> {
        self.saved
            .borrow()
            .as_ref()?
            .values()
            .first()?
            .item()
            .cloned()
    }

    /// Takes the saved state for one backward pass. `retain` keeps the history for another pass;
    /// otherwise the graph is marked consumed and a second pass fails.
    pub(super) fn pick_up(&self, retain: bool) -> Result<SavedState, TensorError> {
        if self.consumed.get() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "graph history has already been consumed",
            ));
        }

        let mut saved = self.saved.borrow_mut();
        if !retain {
            self.consumed.set(true);
        }

        Ok(pick_up(&mut saved, retain))
    }

    pub(super) fn vjp(
        &self,
        saved: &SavedState,
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        (self.differentiation.vjp)(saved.attributes.as_any(), saved.values(), cotangents)
    }

    pub(crate) fn publish_retained(&self, ordinal: usize, value: Rc<Value>) {
        value.pin_save();
        self.retained.borrow_mut().as_mut()[ordinal].value = Some(value);
    }

    pub(crate) fn retained_value(&self, ordinal: usize) -> Option<Rc<Value>> {
        self.retained.borrow().as_ref()[ordinal].value.clone()
    }

    pub(crate) fn clear_retained(&self, ordinal: usize) {
        self.retained.borrow_mut().as_mut()[ordinal].value = None;
    }

    #[cfg(test)]
    pub(crate) fn edges_are_inline(&self) -> bool {
        !matches!(self.edges, Consist::DoubleOver(_))
    }

    #[cfg(test)]
    pub(crate) fn saved_len(&self) -> usize {
        self.saved
            .borrow()
            .as_ref()
            .map_or(0, |saved| saved.values().len())
    }

    #[cfg(test)]
    pub(crate) fn saved_payload_bytes(&self) -> usize {
        self.saved.borrow().as_ref().map_or(0, |saved| {
            saved
                .values()
                .iter()
                .map(|value| match value.retained() {
                    super::saved::RetainedSave::Tensor => {
                        value.layout().numel() * value.layout().element_stride()
                    }
                    super::saved::RetainedSave::Layout | super::saved::RetainedSave::View => 0,
                })
                .sum()
        })
    }
}

/// Borrow of recorded ordinals and per-origin save kinds. No second ordinal list.
#[cfg(test)]
pub(crate) struct DemandSaveView<'a> {
    edges: &'a [Coupler],
    saved: Ref<'a, Option<SavedState>>,
}

/// Exact cache identity of recorded input ordinals and retained save kinds.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct DemandSaveIdentity<'a> {
    edges: &'a [Coupler],
    saves: &'a [SavedValue],
}

impl TrackRef {
    pub(crate) fn as_leaf(&self) -> Option<(&Rc<TrackSlot>, u64)> {
        match self {
            Self::Leaf { slot, generation } => Some((slot, *generation)),
            Self::Node { .. } => None,
        }
    }
}

impl Drop for TrackNode {
    fn drop(&mut self) {
        let mut pending = Vec::new();
        drain_node(self, &mut pending);

        while let Some(parent) = pending.pop() {
            if let TrackParent::Node { node, .. } = parent
                && let Some(mut inner) = Rc::into_inner(node)
            {
                drain_node(&mut inner, &mut pending);
            }
        }
    }
}

/// Whether `next` may follow `previous`: input-origin saves strictly increase and precede every
/// output-origin save. `backhaul::saved_input` relies on it.
fn save_precedes(previous: SavedOrigin, next: SavedOrigin) -> bool {
    match (previous.kind(), next.kind()) {
        (SavedOriginKind::Input, SavedOriginKind::Input) => previous.ordinal() < next.ordinal(),
        (SavedOriginKind::Output, SavedOriginKind::Input) => false,
        _ => true,
    }
}

fn drain_node(node: &mut TrackNode, pending: &mut Vec<TrackParent>) {
    let edges = std::mem::replace(&mut node.edges, Consist::Empty);
    node.saved.replace(None);

    for retained in node.retained.get_mut().as_mut() {
        retained.value = None;
    }

    for coupler in edges {
        pending.push(coupler.parent);
    }
}

/// Records one compiled composition with its already-pruned, invocation-owned saves.
pub(crate) fn record_composite(
    rule: (&'static DifferentiationVTable, SavedAttributes),
    inputs: &[&Tensor],
    captured: (Consist<SavedValue>, &mut [Tensor], &[usize]),
) {
    let (saved, outputs, demand) = captured;

    let edges: Consist<_> = inputs
        .iter()
        .enumerate()
        .filter_map(|(ordinal, input)| {
            if !demand.contains(&ordinal) {
                return None;
            }
            input.track().map(|track| Coupler::from_ref(track, ordinal))
        })
        .collect();

    let node = TrackNode::new((edges, saved, inputs.len()), rule, outputs);

    for (ordinal, output) in outputs.iter_mut().enumerate() {
        output.set_track(Some(TrackRef::Node {
            node: Rc::clone(&node),
            ordinal,
        }));
    }
}

#[cfg(test)]
mod tests;
