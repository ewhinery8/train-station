//! Bind optional resident data and required storage before physical numeric work.
use std::rc::Rc;

use crate::consist::Consist;
use crate::execution::physical;
use crate::execution::publish::{HeldBlock, Publication, publish_output, shared_input};
use crate::execution::value::{ExecState, Value};
use crate::memory::packed::{PackedBorrow, PackedKey};
use crate::memory::{AllocationRequest, NumaLocation, RipTrack, StorageBody};
use crate::operation::TensorSpec;
use crate::plan::layout::{FORMAT, PhysicalSchedule, Preparation, Representation};
use crate::plan::scratch::{PackNeed, RequestDisposition, ScratchPlan};
use crate::plan::{Fusion, scratch};
use crate::runtime::{AdmissionPriority, AdmissionRequest, MemoryKind, ScopedNumeric};
use crate::tensor::Tensor;
use crate::{AllocationPlacement, Plan, Runtime, TensorError};

pub(in crate::execution) struct Bindings<'a> {
    pub frame: Option<RipTrack<'a>>,
    /// The shared backing of every input pack this owner's cache cannot retain.
    pub workspace: Option<Workspace>,
    pub buffers: Vec<Option<HeldBlock>>,
    pub packed: Vec<Option<HeldBlock>>,
    pub residents: Consist<Option<PackedBorrow>>,
    /// Retention key of each input pack the cache can admit, decided at bind time.
    pub keys: Consist<Option<PackedKey>>,
    pub aliases: Consist<Option<usize>>,
    /// Closed node interval over which each input pack must stay valid. An owner's
    /// interval covers every duplicate alias, so its backing outlives the aliases'
    /// last reader.
    pub lifetimes: Consist<(usize, usize)>,
}

impl Bindings<'_> {
    /// The recorded last reader for an input slot, including duplicate pack aliases.
    #[inline]
    pub(in crate::execution) fn last_reader(&self, slot: usize) -> Option<usize> {
        self.lifetimes.as_ref().get(slot).map(|(_, last)| *last)
    }
}

/// One block holding every nonretained input pack of an invocation. Packs whose
/// intervals are disjoint share a slot, so preflight holds the largest of them rather
/// than their sum. The placement is built per call from the owner's cache decision and
/// never stored in the shared compiled plan.
pub(in crate::execution) struct Workspace {
    plan: ScratchPlan,
    block: HeldBlock,
    last: usize,
}

impl Workspace {
    /// Checks out one aligned block for the packs in `needs`, indexed by input slot.
    /// `None` when no pack needs storage or the span is declined; the packs then
    /// check out their own blocks.
    fn acquire(runtime: &Runtime, needs: &[Option<PackNeed>]) -> Result<Option<Self>, TensorError> {
        let Some(last) = needs.iter().flatten().map(|need| need.last).max() else {
            return Ok(None);
        };
        let Some(plan) = ScratchPlan::workspace(needs) else {
            return Ok(None);
        };
        let allocation = runtime.pool().checkout_unique_preferred(
            &AllocationRequest {
                kind: MemoryKind::Host,
                bytes: plan.bytes(),
                alignment: plan.alignment(),
                device: *runtime.cpu_device().expect("CPU"),
            },
            runtime
                .preferred_numa()
                .map_or(NumaLocation::Unknown, NumaLocation::Node),
        )?;
        debug_assert!(allocation.capacity() >= plan.bytes());

        Ok(Some(Self {
            plan,
            block: HeldBlock::new(allocation),
            last,
        }))
    }

    /// Whether input `slot`'s pack lives in this workspace.
    #[inline]
    pub(in crate::execution) fn covers(&self, slot: usize) -> bool {
        self.plan
            .placements
            .get(slot)
            .is_some_and(|placement| placement.disposition == RequestDisposition::PrivateScratch)
    }

    /// The last node that reads any pack in this workspace.
    #[inline]
    pub(in crate::execution) const fn last(&self) -> usize {
        self.last
    }

    /// Base and byte span of input `slot`'s pack. Only the owner's preparation writes
    /// it, after the previous occupant's last reader and before its own first.
    #[inline]
    pub(in crate::execution) fn region(&mut self, slot: usize) -> Option<(*mut u8, usize)> {
        let placement = *self.plan.placements.get(slot)?;
        if placement.disposition != RequestDisposition::PrivateScratch {
            return None;
        }

        let offset = self.plan.slots[placement.slot].offset;
        let allocation = self.block.allocation_mut();
        debug_assert!(offset + placement.bytes <= allocation.capacity());
        let pointer = allocation.as_mut_ptr().wrapping_add(offset);
        debug_assert_eq!(
            pointer.addr() % self.plan.slots[placement.slot].alignment,
            0
        );

        Some((pointer, placement.bytes))
    }
}

/// The retained-pack identity of input `slot` under `plan`'s physical schedule.
pub(in crate::execution) fn packed_key(
    runtime: &Runtime,
    plan: &Plan,
    (representation, slot): (&Representation, usize),
) -> PackedKey {
    let schedule = plan.physical.as_ref().expect("physical binding");

    PackedKey {
        source: schedule.specs[slot].clone(),
        packed: representation.spec.clone(),
        format: FORMAT,
        numerics: plan.numerics,
        target: runtime.cpu_features(),
        epoch: runtime.cpu_hardware().epoch(),
        // The std provider has no page residency observation. The
        // preferences never establish page residency.
        placement: AllocationPlacement {
            preferred: runtime
                .preferred_numa()
                .map_or(NumaLocation::Unknown, NumaLocation::Node),
            observed: NumaLocation::Unknown,
        },
    }
}

/// Whether every retained pack the physical variant `plan` would use for `inputs` is
/// resident right now. `None` when the plan retains no pack. Counts nothing.
pub(crate) fn residency(runtime: &Runtime, plan: &Plan, inputs: &[Rc<Value>]) -> Option<bool> {
    let schedule = plan.physical.as_ref()?;
    let cache = runtime.packed_cache().borrow();

    // A disabled cache retains nothing, so there is no residency to lose.
    if !cache.enabled() {
        return None;
    }

    let mut retained = None;
    for (slot, input) in inputs.iter().enumerate() {
        let Some(representation) = schedule.representations.get(slot).and_then(Option::as_ref)
        else {
            continue;
        };
        if representation.preparation != Preparation::Pack {
            continue;
        }
        let key = packed_key(runtime, plan, (representation, slot));
        let here = cache.resident(input, &key);
        retained = Some(retained.unwrap_or(true) && here);
    }

    retained
}

pub(in crate::execution) fn acquire<'a>(
    runtime: &'a Runtime,
    plan: &'a Plan,
    inputs: &[Rc<Value>],
) -> Result<Bindings<'a>, TensorError> {
    runtime.retry_storage(|| bind(runtime, plan, inputs))
}

fn bind<'a>(
    runtime: &'a Runtime,
    plan: &'a Plan,
    inputs: &[Rc<Value>],
) -> Result<Bindings<'a>, TensorError> {
    let schedule = plan.physical.as_ref().expect("physical binding");
    let count = schedule.specs.len();
    let retained = schedule
        .representations
        .iter()
        .take(inputs.len())
        .any(|representation| {
            representation
                .as_ref()
                .is_some_and(|value| value.preparation == Preparation::Pack)
        });

    let mut bindings = Bindings {
        frame: None,
        workspace: None,
        buffers: (0..count).map(|_| None).collect(),
        packed: (0..count).map(|_| None).collect(),
        residents: (0..if retained { inputs.len() } else { 0 })
            .map(|_| None)
            .collect(),
        keys: (0..if retained { inputs.len() } else { 0 })
            .map(|_| None)
            .collect(),
        aliases: (0..if retained { inputs.len() } else { 0 })
            .map(|_| None)
            .collect(),
        lifetimes: (0..if retained { inputs.len() } else { 0 })
            .map(|_| (0, 0))
            .collect(),
    };

    if retained {
        resolve_packs((runtime, plan), inputs, &mut bindings)?;
    }

    if scratch::enabled() {
        bindings.frame = plan
            .scratch
            .first()
            .map(|scratch| {
                RipTrack::acquire(scratch, runtime.pool(), *runtime.cpu_device().expect("CPU"))
            })
            .transpose()?;
    }

    checkout_outputs((runtime, plan), &mut bindings)?;
    checkout_workspace((runtime, schedule), &mut bindings)?;
    checkout_packs((runtime, schedule), &mut bindings)?;

    Ok(bindings)
}

/// Aliases duplicate packed inputs, resolves each remaining input to a resident pack,
/// a retention key or neither, and records every pack's interval. A pack the cache
/// cannot admit, because retention is disabled or its backing exceeds the byte
/// limit, gets no key: its backing is nonretained for this call and retires at its
/// last reader. The pool supplies the charge including class and allocator padding;
/// a reused block's original charge is still checked at retention.
fn resolve_packs(
    (runtime, plan): (&Runtime, &Plan),
    inputs: &[Rc<Value>],
    bindings: &mut Bindings<'_>,
) -> Result<(), TensorError> {
    let schedule = plan.physical.as_ref().expect("physical binding");
    let enabled = runtime.packed_cache().borrow().enabled();

    // Identity of nonretained packs, so later duplicates still alias them.
    let mut unretained: Vec<Option<PackedKey>> = (0..inputs.len()).map(|_| None).collect();

    for (slot, input) in inputs.iter().enumerate() {
        let Some(representation) = schedule.representations[slot]
            .as_ref()
            .filter(|value| value.preparation == Preparation::Pack)
        else {
            continue;
        };

        bindings.lifetimes.as_mut()[slot] = (representation.first, representation.last);
        let key = packed_key(runtime, plan, (representation, slot));
        let owner = (0..slot).find(|&previous| {
            bindings.keys.as_ref()[previous]
                .as_ref()
                .or(unretained[previous].as_ref())
                == Some(&key)
                && Rc::ptr_eq(input, &inputs[previous])
        });

        if let Some(previous) = owner {
            bindings.aliases.as_mut()[slot] = Some(previous);
            let (first, last) = &mut bindings.lifetimes.as_mut()[previous];
            *first = (*first).min(representation.first);
            *last = (*last).max(representation.last);
            continue;
        }

        if enabled {
            bindings.residents.as_mut()[slot] =
                runtime.packed_cache().borrow_mut().get(input, &key);
        }

        if bindings.residents.as_ref()[slot].is_none() {
            let charge = if enabled {
                runtime.pool().checkout_charge(&AllocationRequest {
                    kind: MemoryKind::Host,
                    bytes: representation.bytes,
                    alignment: 64,
                    device: *runtime.cpu_device().expect("CPU"),
                })?
            } else {
                representation.bytes
            };

            if runtime.packed_cache().borrow().admits_charge(charge) {
                bindings.keys.as_mut()[slot] = Some(key);
            } else {
                unretained[slot] = Some(key);
            }
        }
    }

    Ok(())
}

/// Checks out the held backing of every node output the scratch frame does not cover.
fn checkout_outputs(
    (runtime, plan): (&Runtime, &Plan),
    bindings: &mut Bindings<'_>,
) -> Result<(), TensorError> {
    let schedule = plan.physical.as_ref().expect("physical binding");

    for node in plan.fusion().expect("source").nodes() {
        let slot = node.outputs()[0].index();
        // SAFETY: no region is read or written during preflight. The immutable
        // schedule defines every later initialization and reader interval.
        let scratch = bindings
            .frame
            .as_ref()
            .and_then(|frame| unsafe { frame.region(slot) });

        if scratch.is_none() {
            let representation = schedule.representations[slot]
                .as_ref()
                .filter(|value| value.preparation == Preparation::Producer);
            let bytes = representation.map_or_else(
                || schedule.specs[slot].layout.checkout_bytes(4),
                |value| value.bytes,
            );

            bindings.buffers[slot] =
                Some(physical::checkout(runtime, &schedule.specs[slot], bytes)?);
        }
    }

    Ok(())
}

/// Checks out the one workspace block of every input pack that is not aliased,
/// resident or retainable. Preflight fails here, before numeric work, when it does
/// not fit.
fn checkout_workspace(
    (runtime, schedule): (&Runtime, &PhysicalSchedule),
    bindings: &mut Bindings<'_>,
) -> Result<(), TensorError> {
    if !scratch::enabled() {
        return Ok(());
    }

    let needs: Vec<_> = (0..bindings.lifetimes.as_ref().len())
        .map(|slot| {
            let representation = schedule.representations[slot]
                .as_ref()
                .filter(|value| value.preparation == Preparation::Pack && value.bytes != 0)?;
            let (first, last) = bindings.lifetimes.as_ref()[slot];
            (bindings.aliases.as_ref()[slot].is_none()
                && bindings.residents.as_ref()[slot].is_none()
                && bindings.keys.as_ref()[slot].is_none())
            .then_some(PackNeed {
                bytes: representation.bytes,
                first,
                last,
            })
        })
        .collect();
    bindings.workspace = Workspace::acquire(runtime, &needs)?;
    Ok(())
}

/// Checks out the held backing of every packed input that is neither aliased, resident,
/// in the workspace nor in the scratch frame.
fn checkout_packs(
    (runtime, schedule): (&Runtime, &PhysicalSchedule),
    bindings: &mut Bindings<'_>,
) -> Result<(), TensorError> {
    let count = schedule.specs.len();

    for (slot, representation) in schedule.representations.iter().enumerate() {
        let Some(representation) = representation
            .as_ref()
            .filter(|value| value.preparation == Preparation::Pack)
        else {
            continue;
        };

        // SAFETY: same preflight-only query; no payload access or escaping pointer.
        let scratch = bindings
            .frame
            .as_ref()
            .and_then(|frame| unsafe { frame.region(count + slot) });

        if scratch.is_none()
            && !bindings
                .workspace
                .as_ref()
                .is_some_and(|workspace| workspace.covers(slot))
            && bindings
                .aliases
                .as_ref()
                .get(slot)
                .is_none_or(Option::is_none)
            && bindings
                .residents
                .as_ref()
                .get(slot)
                .is_none_or(Option::is_none)
        {
            bindings.packed[slot] = Some(physical::checkout(
                runtime,
                &representation.spec,
                representation.bytes,
            )?);
        }
    }

    Ok(())
}

pub(in crate::execution) fn fallback(
    runtime: &Runtime,
    (source, inputs): (&Fusion, &[Rc<Value>]),
    publication: Publication<'_>,
) -> Result<(), TensorError> {
    let outputs = runtime.without_fusion(|| {
        let operands: Vec<_> = inputs
            .iter()
            .map(|input| Tensor::from_value(Rc::clone(input)))
            .collect();
        source.apply_unfused(runtime, &operands.iter().collect::<Vec<_>>())
    })?;

    let leases: Vec<_> = outputs
        .iter()
        .map(|output| shared_input(output.value()))
        .collect::<Result<_, _>>()?;

    if publication.execution.state.get() == ExecState::BadOrder {
        return Err(publication.execution.cloned_failure());
    }

    for (ordinal, lease) in leases.into_iter().enumerate() {
        publish_output(publication, ordinal, StorageBody::Shared(lease));
    }

    Ok(())
}

struct PreparationJob<'a> {
    input: (*const u8, &'a TensorSpec),
    output: (*mut u8, &'a crate::plan::layout::Representation),
}

// SAFETY: this descriptor contains only immutable checked metadata and scoped
// source/destination spans. The owner keeps the input and exclusive output alive
// until place_numeric joins; no Rc, Runtime or owner-local state reaches workers.
unsafe impl Send for PreparationJob<'_> {}
// SAFETY: same scoped span contract; only this job writes the exclusive output.
unsafe impl ScopedNumeric for PreparationJob<'_> {
    type Output = ();
    fn run(self) -> Result<(), TensorError> {
        // SAFETY: prepare's caller proves the complete source/destination spans.
        unsafe {
            physical::prepare(self.input, self.output.0, self.output.1);
        }
        Ok(())
    }
}

/// # Safety
/// Source spans its checked layout, destination is exclusive whole representation
/// backing. Both remain live through the joined scoped preparation.
pub(in crate::execution) unsafe fn prepare(
    runtime: &Runtime,
    input: (*const u8, &TensorSpec),
    output: (*mut u8, &Representation),
) -> Result<(), TensorError> {
    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(runtime.cpu_client(), 1, AdmissionPriority::Production)
            .with_preferred_numa(runtime.preferred_numa()),
        |grant| {
            let exact = grant.exact_team(runtime.cpu_client(), 1)?;
            let job = PreparationJob { input, output };
            if exact.places_on_worker() {
                exact.place_numeric(job)
            } else {
                job.run()
            }
        },
    )??;

    Ok(())
}
