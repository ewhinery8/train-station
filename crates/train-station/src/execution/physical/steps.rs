//! Per-node steps of the serialized physical walk: pack, produce, retire, retain, publish.
use std::ptr;
use std::rc::Rc;
use std::slice;

use super::{execute_bound, padding, record};
use crate::execution::physical::tiles::run_tiles;
use crate::execution::publish::{Publication, input_span, publish_output};
use crate::execution::value::{ExecState, Execution, Value};
use crate::execution::{physical, physical::binding::Bindings};
use crate::kernel::{KernelInput, KernelOutput};
use crate::memory::StorageBody;
use crate::plan::layout::{PhysicalSchedule, Preparation, Representation};
use crate::plan::{Fusion, Plan, RegionNode};
use crate::{Runtime, TensorError};

/// A source or packed operand: base address and byte capacity.
type Span = (*const u8, usize);

/// One serialized walk over the source nodes: the spans every later node reads.
pub(super) struct PhysicalRun<'a> {
    runtime: &'a Runtime,
    schedule: &'a PhysicalSchedule,
    source: &'a Fusion,
    execution: &'a Execution,
    inputs: &'a [Rc<Value>],
    spans: Vec<Span>,
    packed_spans: Vec<Option<Span>>,
}

impl<'a> PhysicalRun<'a> {
    #[inline]
    pub(super) fn new(
        (runtime, execution): (&'a Runtime, &'a Execution),
        plan: &'a Plan,
        inputs: &'a [Rc<Value>],
    ) -> Result<Self, TensorError> {
        let source = plan.fusion().expect("physical source");
        let schedule = plan.physical.as_ref().expect("physical schedule");
        let packed_spans = vec![None; schedule.specs.len()];
        let mut spans = vec![(ptr::null(), 0); schedule.specs.len()];

        for (slot, input) in inputs.iter().enumerate() {
            spans[slot] = input_span(input)?;
        }

        Ok(Self {
            runtime,
            schedule,
            source,
            execution,
            inputs,
            spans,
            packed_spans,
        })
    }

    #[inline]
    pub(super) fn source(&self) -> &'a Fusion {
        self.source
    }

    /// Packs every input whose representation first appears at this node.
    #[inline]
    pub(super) fn pack(
        &mut self,
        bindings: &mut Bindings<'_>,
        (ordinal, node): (usize, &RegionNode),
    ) -> Result<(), TensorError> {
        let schedule = self.schedule;

        for input in node.inputs().iter() {
            let slot = input.index();
            if let Some(representation) = &schedule.representations[slot]
                && representation.preparation == Preparation::Pack
                && representation.first == ordinal
                && self.packed_spans[slot].is_none()
            {
                let owner = bindings
                    .aliases
                    .as_ref()
                    .get(slot)
                    .copied()
                    .flatten()
                    .unwrap_or(slot);

                if let Some(resident) = bindings
                    .residents
                    .as_ref()
                    .get(slot)
                    .and_then(Option::as_ref)
                {
                    self.packed_spans[slot] = Some(resident.span());
                    record(
                        self.runtime,
                        "physical_resident",
                        (representation, resident.span().1),
                    );
                } else if let Some(span) = self.packed_spans[owner] {
                    self.packed_spans[slot] = Some(span);
                } else {
                    self.prepare_pack(bindings, (representation, slot, owner))?;
                }
            }
        }

        Ok(())
    }

    #[inline]
    fn prepare_pack(
        &mut self,
        bindings: &mut Bindings<'_>,
        (representation, slot, owner): (&Representation, usize, usize),
    ) -> Result<(), TensorError> {
        let runtime = self.runtime;
        let schedule = self.schedule;

        // SAFETY: serialized source calls join before the next begins.
        let region = bindings
            .frame
            .as_ref()
            .and_then(|frame| unsafe { frame.region(schedule.specs.len() + owner) })
            .or_else(|| {
                bindings
                    .workspace
                    .as_mut()
                    .and_then(|workspace| workspace.region(owner))
            });

        let (pointer, capacity) = region.unwrap_or_else(|| {
            let allocation = bindings.packed[owner]
                .as_mut()
                .expect("preflight pack")
                .allocation_mut();
            (allocation.as_mut_ptr(), allocation.capacity())
        });

        // SAFETY: source is initialized; exclusive preflight backing
        // covers the whole checked representation and its padding.
        unsafe {
            physical::binding::prepare(
                runtime,
                (self.spans[slot].0, &schedule.specs[slot]),
                (pointer, representation),
            )?;
        }

        runtime
            .packed_cache()
            .borrow_mut()
            .note_pack(representation.bytes);
        record(runtime, "physical_pack", (representation, capacity));
        self.packed_spans[slot] = Some((pointer.cast_const(), capacity));
        self.packed_spans[owner] = self.packed_spans[slot];
        Ok(())
    }

    /// Runs the node's kernel into its private or escaping output backing.
    #[inline]
    pub(super) fn produce(
        &mut self,
        bindings: &mut Bindings<'_>,
        (ordinal, node): (usize, &RegionNode),
    ) -> Result<(), TensorError> {
        let runtime = self.runtime;
        let schedule = self.schedule;
        let frame = &bindings.frame;
        let buffers = &mut bindings.buffers;
        let plan = &schedule.nodes[ordinal];
        let slot = node.outputs()[0].index();
        let output = &plan.outputs[0];
        let representation = schedule.representations[slot]
            .as_ref()
            .filter(|representation| representation.preparation == Preparation::Producer);

        // SAFETY: private outputs never publish; the complete source schedule
        // joins workers at each node and closed lifetimes prevent input overlap.
        let region = frame
            .as_ref()
            .and_then(|frame| unsafe { frame.region(slot) });
        let (pointer, capacity) = region.unwrap_or_else(|| {
            let allocation = buffers[slot]
                .as_mut()
                .expect("preflight output")
                .allocation_mut();
            (allocation.as_mut_ptr(), allocation.capacity())
        });

        let operands = self.operands(node, plan);
        // SAFETY: fresh exclusive backing covers the selected private/public map.
        let mut output_call = frame
            .as_ref()
            .and_then(|frame| {
                // SAFETY: same checked private output and closed lifetime as above;
                // the returned kernel borrow cannot outlive the invocation frame.
                unsafe { KernelOutput::scratch(output.as_borrowed(), frame, slot) }
            })
            .unwrap_or_else(|| {
                // SAFETY: individually held escaping/whole-buffer output.
                unsafe { KernelOutput::new(output.as_borrowed(), pointer, capacity) }
            });

        if let Some(walk) = &schedule.walks[ordinal] {
            run_tiles(runtime, (plan, walk), (&operands, &mut output_call))?;
        } else {
            execute_bound(
                runtime,
                plan,
                (&operands, slice::from_mut(&mut output_call)),
            )?;
        }

        if self.execution.state.get() == ExecState::BadOrder {
            return Err(self.execution.cloned_failure());
        }

        if let Some(representation) = representation {
            // SAFETY: producer has initialized every logical row. Fill only
            // its exclusive pitch gaps before readers; logical first writes
            // stay on the producer's admitted workers instead of the owner.
            unsafe {
                padding(pointer, representation);
            }
            record(runtime, "physical_producer", (representation, capacity));
        }

        self.spans[slot] = (pointer.cast_const(), capacity);
        Ok(())
    }

    #[inline]
    fn operands<'p>(&self, node: &RegionNode, plan: &'p Plan) -> Vec<KernelInput<'p>> {
        node.inputs()
            .iter()
            .enumerate()
            .map(|(position, input)| {
                let slot = input.index();
                let (ptr, capacity) = if node.identity().name == "matmul" && position == 1 {
                    self.packed_spans[slot].unwrap_or(self.spans[slot])
                } else {
                    self.spans[slot]
                };
                // SAFETY: ordinary or initialized prepared input remains held until
                // the recorded last reader; Plan's input selects its matching map.
                unsafe { KernelInput::new(plan.inputs[position].as_borrowed(), ptr, capacity) }
            })
            .collect()
    }

    /// Releases the buffers and packs whose last reader was this node. A pack's last
    /// reader is the latest of its duplicate aliases, and the shared workspace goes
    /// with the last pack it holds. A keyed pack waits for the retention pass.
    #[inline]
    pub(super) fn retire(&mut self, bindings: &mut Bindings<'_>, ordinal: usize) {
        let schedule = self.schedule;

        for index in 0..bindings.buffers.len() {
            if schedule.last[index] == ordinal && !self.spans[index].0.is_null() {
                bindings.buffers[index] = None;
            }

            let Some(representation) = &schedule.representations[index] else {
                continue;
            };
            let last = bindings.last_reader(index).unwrap_or(representation.last);

            if last != ordinal {
                continue;
            }

            if let Some(resident) = bindings.residents.as_mut().get_mut(index) {
                *resident = None;
            }

            if bindings
                .keys
                .as_ref()
                .get(index)
                .is_none_or(Option::is_none)
            {
                bindings.packed[index] = None;
                self.packed_spans[index] = None;
            }
        }

        if bindings
            .workspace
            .as_ref()
            .is_some_and(|workspace| workspace.last() == ordinal)
        {
            bindings.workspace = None;
        }
    }

    /// Moves each completed retained pack into the packed cache when it admits the charge.
    #[inline]
    pub(super) fn retain(&self, bindings: &mut Bindings<'_>) {
        let runtime = self.runtime;
        let packed = &mut bindings.packed;

        for (slot, key) in bindings.keys.as_mut().iter_mut().enumerate() {
            if let Some(key) = key.take() {
                let charge = packed[slot]
                    .as_mut()
                    .expect("completed retained pack")
                    .allocation_mut()
                    .charge();
                if runtime.packed_cache().borrow().admits_charge(charge) {
                    let allocation = packed[slot]
                        .take()
                        .expect("completed retained pack")
                        .release();
                    let lease = allocation.into_lease();
                    runtime
                        .packed_cache()
                        .borrow_mut()
                        .insert(&self.inputs[slot], (key, lease));
                } else {
                    packed[slot] = None;
                }
            }
        }
    }

    /// Publishes the fresh escaping outputs in source order.
    #[inline]
    pub(super) fn publish(&self, bindings: &mut Bindings<'_>, publication: Publication<'_>) {
        for (ordinal, slot) in self.source.outputs().iter().enumerate() {
            let held = bindings.buffers[slot.index()]
                .take()
                .expect("fresh escaping output");
            publish_output(publication, ordinal, StorageBody::Unique(held.release()));
        }
    }
}
