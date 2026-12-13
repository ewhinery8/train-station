//! Reverse-mode pass: discovery, VJP application, and slot publication.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;

use crate::consist::Consist;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::runtime::Runtime;
use crate::tensor::Tensor;

use crate::gradtrack::graph::{TrackNode, TrackParent, TrackRef, TrackSlot};
use crate::gradtrack::saved::set_out;
use crate::gradtrack::sparse::{Contribution, Pending, sum_existing, sum_values};
use crate::gradtrack::{SavedOrigin, SavedOriginKind, SavedValue};

mod dtype;
mod functional;
mod indexed;
#[cfg(test)]
mod tests;
use indexed::NodeTable;
#[cfg(feature = "validation")]
pub(crate) use indexed::with_indexed_nodes;
mod start;
pub(crate) use functional::gradients;
pub(crate) use start::{run, run_many};

/// Owner-local unwind/reentrancy guard for a reverse-mode pass.
pub(crate) struct AirBrake {
    runtime: Runtime,
    _local: PhantomData<*const ()>,
}

/// Reverse-mode pass state. Discovery, partial cotangents, staged slot writes.
struct Backhaul {
    functional: Option<Box<functional::Functional>>,
    retain: bool,
    nodes: NodeTable,
    leaves: HashMap<u64, LeafWork>,
    ready: Vec<usize>,
    deferred: super::deferred::DeferredWork,
    order: Option<Vec<usize>>,
}

struct NodeWork {
    node: Rc<TrackNode>,
    remaining: usize,
    outputs: Consist<Pending>,
    retain: Consist<Option<Tensor>>,
}

struct LeafWork {
    slot: Rc<TrackSlot>,
    generation: u64,
    cotangent: Pending,
}

struct StagedSlot {
    slot: Rc<TrackSlot>,
    value: Rc<Value>,
}

struct StagedRetain {
    ordinal: usize,
    node: Rc<TrackNode>,
    value: Rc<Value>,
}

impl AirBrake {
    pub(super) fn engage(runtime: &Runtime) -> Result<Self, TensorError> {
        if runtime.air_brake_held() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "nested reverse-mode pass on this owner",
            ));
        }
        runtime.set_air_brake(true);
        Ok(Self {
            runtime: Runtime::clone(runtime),
            _local: PhantomData,
        })
    }
}

impl Drop for AirBrake {
    fn drop(&mut self) {
        self.runtime.set_air_brake(false);
    }
}

fn check_leaf(slot: &TrackSlot, generation: u64) -> Result<(), TensorError> {
    if slot.generation() != generation {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "stale leaf clone cannot receive gradients",
        ));
    }
    Ok(())
}

impl Backhaul {
    fn discover(roots: &[&TrackRef], retain: bool, ordered: bool) -> Result<Self, TensorError> {
        let mut nodes = HashMap::new();
        let mut leaves = HashMap::new();
        let mut order = ordered.then(Vec::new);
        let mut stack = Vec::with_capacity(roots.len());

        for track in roots.iter().rev() {
            match track {
                TrackRef::Node { node, .. } => stack.push(Rc::clone(node)),
                TrackRef::Leaf { slot, generation } => {
                    check_leaf(slot, *generation)?;
                    leaves
                        .entry(slot.leaf_id().raw())
                        .or_insert_with(|| LeafWork {
                            slot: Rc::clone(slot),
                            generation: *generation,
                            cotangent: Pending::Empty,
                        });
                }
            }
        }

        while let Some(node) = stack.pop() {
            let key = ptr_key(&*node);
            if nodes.contains_key(&key) {
                continue;
            }

            if node.consumed() {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "graph history has already been consumed",
                ));
            }

            for coupler in node.edges() {
                match coupler.parent() {
                    TrackParent::Node { node: parent, .. } => stack.push(Rc::clone(parent)),
                    TrackParent::Leaf(slot) => {
                        if slot.generation() != coupler.generation() {
                            return Err(TensorError::new(
                                ErrorKind::Gradient,
                                "leaf generation changed during recording",
                            ));
                        }
                        leaves
                            .entry(slot.leaf_id().raw())
                            .or_insert_with(|| LeafWork {
                                slot: Rc::clone(slot),
                                generation: coupler.generation(),
                                cotangent: Pending::Empty,
                            });
                    }
                }
            }

            if let Some(order) = &mut order {
                order.push(key);
            }

            let arity = node.output_arity();
            nodes.insert(
                key,
                NodeWork {
                    node,
                    remaining: 0,
                    outputs: (0..arity).map(|_| Pending::Empty).collect(),
                    retain: (0..arity).map(|_| None).collect(),
                },
            );
        }

        let mut parent_counts = Vec::new();
        for work in nodes.values() {
            for coupler in work.node.edges() {
                if let TrackParent::Node { node: parent, .. } = coupler.parent() {
                    parent_counts.push(ptr_key(&**parent));
                }
            }
        }

        for key in parent_counts {
            if let Some(parent_work) = nodes.get_mut(&key) {
                parent_work.remaining += 1;
            }
        }

        Ok(Self {
            functional: None,
            retain,
            nodes: NodeTable::new(nodes),
            leaves,
            ready: Vec::new(),
            deferred: super::deferred::DeferredWork::default(),
            order,
        })
    }

    fn deposit(&mut self, track: &TrackRef, seed: Tensor) -> Result<(), TensorError> {
        let pending = match track {
            TrackRef::Node { node, ordinal } => {
                let key = self.nodes.root_key(ptr_key(&**node));
                &mut self
                    .nodes
                    .get_mut(&key)
                    .expect("discovered root")
                    .outputs
                    .as_mut()[*ordinal]
            }
            TrackRef::Leaf { slot, .. } => {
                &mut self
                    .leaves
                    .get_mut(&slot.leaf_id().raw())
                    .expect("discovered leaf")
                    .cotangent
            }
        };

        if matches!(pending, Pending::Empty) {
            *pending = Pending::Dense(seed);
            Ok(())
        } else {
            pending.add(Contribution::Dense(&seed))
        }
    }

    fn apply(&mut self) -> Result<(), TensorError> {
        self.ready = if let Some(order) = self.order.take() {
            order
                .into_iter()
                .rev()
                .filter(|key| self.nodes[key].remaining == 0)
                .collect()
        } else {
            self.nodes
                .iter()
                .filter(|(_, work)| work.remaining == 0)
                .map(|(key, _)| key)
                .collect()
        };

        let mut finished = 0usize;
        while let Some(key) = self.ready.pop() {
            self.apply_node(key)?;
            finished += 1;
        }

        if finished != self.nodes.len() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "gradient graph is not a finite DAG",
            ));
        }

        Ok(())
    }

    fn apply_node(&mut self, key: usize) -> Result<(), TensorError> {
        if self.functional.is_some() {
            return self.apply_functional(key);
        }

        let (node, cotangents) = {
            let work = self.nodes.get_mut(&key).expect("discovered node");
            let arity = work.node.output_arity();
            let cotangents = (0..arity)
                .map(|ordinal| {
                    match std::mem::take(&mut work.outputs.as_mut()[ordinal]).into_tensor() {
                        Some(tensor) => Ok(tensor),
                        None => work.node.zero_cotangent(ordinal),
                    }
                })
                .collect::<Result<Consist<Tensor>, _>>()?;
            (Rc::clone(&work.node), cotangents)
        };

        let saved = node.pick_up(self.retain)?;
        let deferred = (node.differentiation().can_defer)();

        if !deferred || cotangents.as_ref().iter().any(|tensor| tensor.numel() == 0) {
            self.deferred.flush()?;
            for tensor in cotangents.as_ref() {
                tensor.eval()?;
            }
        }

        if let Some(vjp) = node.differentiation().requested_vjp {
            let parts = super::requested::bind_requested(
                (vjp, saved.attributes.as_any()),
                node.edges(),
                (saved.values(), cotangents.as_ref()),
            )?;

            self.stage_retained(key, (&node, cotangents.as_ref()))?;

            for (edge, (coupler, part)) in node.edges().iter().zip(parts.as_ref()).enumerate() {
                if !deferred {
                    part.eval()?;
                }
                self.accumulate(
                    (coupler.parent(), self.nodes.parent_key(key, edge)),
                    Contribution::Dense(part),
                )?;
            }
        } else if let Some(item) = saved.values().first().and_then(SavedValue::item) {
            // An iterator item adds its cotangent into the parent's shared buffer in place; its
            // total VJP (`item_adjoint`) would build one parent-shaped tensor per item.
            self.stage_retained(key, (&node, cotangents.as_ref()))?;
            self.accumulate(
                (node.edges()[0].parent(), self.nodes.parent_key(key, 0)),
                Contribution::Item(item, &cotangents.as_ref()[0]),
            )?;
        } else {
            let inputs = Consist::from_vec(node.vjp(&saved, cotangents.as_ref())?);

            if inputs.len() != node.input_arity() {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "VJP contribution count does not match input arity",
                ));
            }

            self.stage_retained(key, (&node, cotangents.as_ref()))?;
            let mut cursor = 0;
            for (edge, coupler) in node.edges().iter().enumerate() {
                let part = &inputs.as_ref()[coupler.input_ordinal()];
                let expected = saved_input(saved.values(), &mut cursor, coupler.input_ordinal())
                    .ok_or_else(|| TensorError::gradient("original input metadata is missing"))?;

                expected.validate_contribution(part, &cotangents.as_ref()[0])?;
                part.eval()?;

                self.accumulate(
                    (coupler.parent(), self.nodes.parent_key(key, edge)),
                    Contribution::Dense(part),
                )?;
            }
        }
        set_out(saved);
        Ok(())
    }

    fn stage_retained(
        &mut self,
        key: usize,
        outputs: (&TrackNode, &[Tensor]),
    ) -> Result<(), TensorError> {
        let (node, cotangents) = outputs;

        for (ordinal, gy) in cotangents.iter().enumerate() {
            if !node.retain_grad_requested(ordinal) {
                continue;
            }

            let combined = match node.retained_value(ordinal) {
                Some(existing) => Tensor::from_value(sum_values(existing, gy.value())?),
                None => gy.detach(),
            };

            self.nodes
                .get_mut(&key)
                .expect("discovered node")
                .retain
                .as_mut()[ordinal] = Some(combined);
        }

        Ok(())
    }

    fn accumulate(
        &mut self,
        (parent, indexed_key): (&TrackParent, Option<usize>),
        contribution: Contribution<'_>,
    ) -> Result<(), TensorError> {
        match parent {
            TrackParent::Leaf(slot) => {
                let work = self
                    .leaves
                    .get_mut(&slot.leaf_id().raw())
                    .expect("discovered leaf");
                work.cotangent.add(contribution)?;

                if let Pending::Dense(tensor) = &work.cotangent {
                    self.deferred.admit(tensor)?;
                }
            }
            TrackParent::Node { node, ordinal } => {
                let key = indexed_key.unwrap_or_else(|| ptr_key(&**node));
                let work = self.nodes.get_mut(&key).expect("discovered parent");
                work.outputs.as_mut()[*ordinal].add(contribution)?;

                if let Pending::Dense(tensor) = &work.outputs.as_ref()[*ordinal] {
                    self.deferred.admit(tensor)?;
                }

                let previous = work.remaining;
                work.remaining = previous - 1;
                if previous == 1 {
                    self.ready.push(key);
                }
            }
        }

        Ok(())
    }

    fn commit(&mut self) -> Result<(), TensorError> {
        let mut staged_leaves = Vec::new();
        for work in self.leaves.values_mut() {
            if work.slot.generation() != work.generation {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "leaf generation changed during reverse-mode pass",
                ));
            }
            let Some(cotangent) = work.cotangent.settle() else {
                continue;
            };
            let value = sum_existing(&work.slot, Rc::clone(cotangent.value()))?;
            Tensor::from_value(Rc::clone(&value)).eval()?;
            staged_leaves.push(StagedSlot {
                slot: Rc::clone(&work.slot),
                value,
            });
        }

        let mut staged_retain = Vec::new();
        for work in self.nodes.values() {
            for (ordinal, tensor) in work.retain.as_ref().iter().enumerate() {
                if let Some(tensor) = tensor {
                    tensor.eval()?;
                    staged_retain.push(StagedRetain {
                        ordinal,
                        node: Rc::clone(&work.node),
                        value: Rc::clone(tensor.value()),
                    });
                }
            }
        }

        // All evaluation/callbacks are complete before validating and publishing.
        for work in self.leaves.values() {
            check_leaf(&work.slot, work.generation)?;
        }

        for staged in staged_leaves {
            staged.slot.publish(staged.value);
        }
        for staged in staged_retain {
            staged.node.publish_retained(staged.ordinal, staged.value);
        }

        Ok(())
    }
}

/// The save recorded for input `ordinal`, or `None` when that edge saved nothing.
///
/// `record_operation` emits edges in strictly increasing input ordinal and `collect_saves` emits
/// the input-origin saves in the same order, ahead of every output-origin save
/// (`TrackNode::new` asserts it in debug builds). One `cursor` therefore serves every edge of a
/// node in a single pass: O(edges + saves), where a per-edge scan is quadratic in the input count
/// of a variadic stack or concatenate.
#[inline]
pub(super) fn saved_input<'a>(
    saved: &'a [SavedValue],
    cursor: &mut usize,
    ordinal: usize,
) -> Option<&'a SavedValue> {
    while let Some(value) = saved.get(*cursor) {
        let origin = value.origin();
        if origin.kind() != SavedOriginKind::Input || origin.ordinal() >= ordinal {
            return (origin == SavedOrigin::input(ordinal)).then_some(value);
        }
        *cursor += 1;
    }
    None
}

fn ptr_key<T: ?Sized>(value: &T) -> usize {
    std::ptr::from_ref(value) as *const () as usize
}
