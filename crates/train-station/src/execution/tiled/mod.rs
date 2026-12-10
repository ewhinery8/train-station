//! Invocation-owned tile storage, native block dispatch and atomic publication.
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::slice;

use crate::execution::gather::{GATHER_MAX, Gather, TileGather};
use crate::execution::planned::source_fallback;
use crate::execution::publish::{
    HeldBlock, OutputPlan, checkout_output, input_span, snapshot_inputs,
};
use crate::execution::tiled::tuning::choose;
use crate::execution::trial_subject::TrialSubject;
use crate::execution::value::{Destinations, ExecState, Execution, Inputs, StorageState, Value};
use crate::kernel::{
    CostInput, FallbackReason, KernelConfiguration, KernelIdentity, SelectedPath, TileCall,
    TileFailure, bind_configuration, estimate_cost, partition_contiguous,
};
use crate::layout::Layout;
use crate::memory::{RipTrack, StorageBody};
use crate::plan::{Plan, TileInput, TiledSchedule, issued_per_element};
use crate::runtime::{Follow, Runtime, TeamGrant};
use crate::{AdmissionPriority, AdmissionRequest, Catalog, ErrorKind, Executable, TensorError};
pub(super) mod batch;
pub(super) mod tuning;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Failure {
    pub(super) operation: usize,
    pub(super) hit: TileFailure,
}

pub(super) struct RankState {
    pub(super) scratch: [*mut f32; 2],
    /// Tile buffers of gathered inputs; unused when every input is packed.
    pub(super) gather: [*mut f32; GATHER_MAX],
    pub(super) failure: UnsafeCell<Option<Failure>>,
}

pub(super) struct TileJob<'a> {
    pub(super) schedule: &'a TiledSchedule,
    pub(super) catalog: &'a Catalog,
    pub(super) inputs: &'a [*const f32],
    pub(super) output: *mut f32,
    pub(super) numel: usize,
    pub(super) elements: usize,
    pub(super) ranks: &'a [RankState],
    pub(super) configuration: KernelConfiguration,
    /// Present only for a guarded plan with at least one non-packed input.
    pub(super) gather: Option<TileGather<'a>>,
}
// SAFETY: inputs are initialized and retained on the parked owner; output
// tile partitions are disjoint. Each rank is invoked exactly once and is the
// sole accessor of its scratch/failure cell. The team joins before publication
// or reclamation. Only immutable Send+Sync catalog/code metadata crosses threads.
unsafe impl Sync for TileJob<'_> {}

impl TileJob<'_> {
    pub(super) fn run(&self, rank: usize) {
        let tiles = self.numel.div_ceil(self.elements);
        let (first, last) = partition_contiguous(tiles, rank, self.ranks.len());
        // SAFETY: this joined rank is the unique accessor of these cells.
        let scratch = self.ranks[rank].scratch;
        let mut failure = None;

        for tile in first..last {
            let start = tile * self.elements;
            let length = (self.numel - start).min(self.elements);

            let gathered = match &self.gather {
                // SAFETY: inputs are initialized and retained on the parked owner, the
                // tile lies in the output, and this rank owns its gather buffers.
                Some(gather) => unsafe { gather.fill(&self.ranks[rank].gather, (start, length)) },
                None => [ptr::null::<f32>(); GATHER_MAX],
            };

            let mut ordinal = 0;
            let mut block = 0;
            while ordinal < self.schedule.nodes.len() {
                let node = &self.schedule.nodes[ordinal];
                let step = if node.paired { 2 } else { 1 };
                let destination = ordinal + step - 1;
                let mut operands: [&[f32]; 2] = [&[], &[]];

                for (operand, source) in operands.iter_mut().zip(node.inputs.iter()) {
                    let ptr = match source {
                        TileInput::External(index) => {
                            match self.gather.as_ref().and_then(|gather| gather.slot(*index)) {
                                Some(slot) => gathered[slot],
                                // SAFETY: the tile lies in this initialized packed input.
                                None => unsafe { self.inputs[*index].add(start) },
                            }
                        }
                        TileInput::Previous => {
                            // SAFETY: previous body succeeded and initialized the
                            // other reusable slot for exactly this tile length.
                            scratch[(block + 1) % 2]
                        }
                    };
                    // SAFETY: source invariants above prove this initialized span.
                    *operand = unsafe { slice::from_raw_parts(ptr, length) };
                }

                let output = if destination + 1 == self.schedule.nodes.len() {
                    // SAFETY: rank tile partitions are disjoint in the fresh output.
                    unsafe { self.output.add(start) }
                } else {
                    // SAFETY: this slot differs from the preceding input slot;
                    // only this rank accesses it, and it has full tile capacity.
                    scratch[block % 2]
                };

                debug_assert!(
                    operands
                        .iter()
                        .take(node.inputs.len())
                        .all(|input| input.as_ptr() != output.cast_const())
                );

                let call = TileCall {
                    inputs: &operands[..node.inputs.len()],
                    // SAFETY: disjoint, exclusive writable span established above.
                    output: unsafe {
                        slice::from_raw_parts_mut(output.cast::<MaybeUninit<f32>>(), length)
                    },
                    configuration: node.configuration.fusion_body(self.configuration),
                };

                let result = if node.paired {
                    self.catalog.kernels()[node.kernel].run_pair(
                        (
                            node.attributes.as_any(),
                            self.schedule.nodes[ordinal + 1].attributes.as_any(),
                        ),
                        call,
                    );
                    Ok(())
                } else {
                    self.catalog.kernels()[node.kernel].run_tile(node.attributes.as_any(), call)
                };

                if let Err(mut hit) = result {
                    hit.index += start;
                    let candidate = Failure {
                        operation: ordinal,
                        hit,
                    };
                    if failure.is_none_or(|old: Failure| {
                        (candidate.operation, candidate.hit.index) < (old.operation, old.hit.index)
                    }) {
                        failure = Some(candidate);
                    }
                    // Later bodies cannot inspect a failed producer's output.
                    break;
                }

                ordinal += step;
                block += 1;
            }
        }

        // SAFETY: uniquely owned rank result, read only after the team joins.
        unsafe {
            *self.ranks[rank].failure.get() = failure;
        }
    }
}

/// How a launch acquires its storage: production may release optional ownership and
/// retry once; a trial never takes anything from resident data.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Storage {
    Production,
    Trial,
}

/// A completed team run: the filled output block and what bound it.
pub(super) struct Launched {
    pub(super) held: HeldBlock,
    pub(super) configuration: KernelConfiguration,
    pub(super) fallback: FallbackReason,
    pub(super) failure: Option<Failure>,
}

/// One invocation's inputs, ready for numeric work: raw packed addresses, the gather
/// roles of non-packed operands and the output layout. The same run serves the
/// production launch and every trial launch of the call.
pub(super) struct TiledRun<'a> {
    pub(super) executable: &'a Executable,
    pub(super) schedule: &'a TiledSchedule,
    pub(super) runtime: &'a Runtime,
    inputs: &'a [Rc<Value>],
    pointers: Vec<*const f32>,
    gather: Option<Gather>,
    layout: &'a Layout,
}

impl<'a> TiledRun<'a> {
    /// Classifies the inputs of one invocation. `None` means more inputs need a
    /// gather buffer than the plan reserved, so the complete source must run before
    /// any storage or worker is committed.
    pub(super) fn new(
        inputs: &'a [Rc<Value>],
        executable: &'a Executable,
        layout: &'a Layout,
    ) -> Result<Option<Self>, TensorError> {
        let schedule = executable.plan().tiled.as_ref().expect("tiled plan");
        let runtime = inputs[0].runtime();

        let pointers: Vec<_> = inputs
            .iter()
            .map(|input| {
                input_span(input).map(|(ptr, _)| {
                    // SAFETY: admission proves packed native F32 and the checked byte offset.
                    unsafe { ptr.add(input.layout().byte_offset()).cast::<f32>() }
                })
            })
            .collect::<Result<_, _>>()?;

        let gather = if schedule.guarded {
            let Some(gather) = Gather::classify(inputs, &pointers, (layout, schedule.gather_slots))
            else {
                return Ok(None);
            };
            Some(if schedule.walk.is_none() {
                gather.with_walk(inputs, layout)
            } else {
                gather
            })
        } else {
            None
        };

        Ok(Some(Self {
            executable,
            schedule,
            runtime,
            inputs,
            pointers,
            gather,
            layout,
        }))
    }

    /// The operands of this invocation.
    #[inline]
    pub(super) const fn inputs(&self) -> &'a [Rc<Value>] {
        self.inputs
    }

    /// Elements and flops this invocation issues, for the tuning work gate.
    pub(super) fn work(&self) -> (u64, u64) {
        let numel = self.layout.numel() as u64;
        (
            numel * 4 * issued_per_element(&self.schedule.nodes),
            numel * self.schedule.nodes.len() as u64,
        )
    }

    fn tile_gather(&self) -> Option<TileGather<'_>> {
        self.gather
            .as_ref()
            .filter(|gather| gather.count() > 0)
            .map(|gather| TileGather {
                gather,
                walk: self
                    .schedule
                    .walk
                    .as_ref()
                    .or(gather.local())
                    .expect("a gathering invocation has a traversal"),
                origins: &self.pointers,
            })
    }

    /// Binds `choice` to the actual grant, checks out the output block and scratch
    /// frame, and runs every rank to the join. A production launch binds the nearest
    /// legal schedule of the plan's finite list to a smaller grant; a trial runs
    /// exactly the schedule it names.
    pub(super) fn launch(
        &self,
        grant: &TeamGrant<'_>,
        (output, preferred, storage): (&OutputPlan<'_>, KernelConfiguration, Storage),
    ) -> Result<Launched, TensorError> {
        let runtime = self.runtime;
        let schedule = self.schedule;

        let (configuration, fallback) = match storage {
            Storage::Production => bind_configuration(
                preferred,
                &schedule.configurations,
                (grant.team_size(), None),
            )?,
            Storage::Trial => (preferred, FallbackReason::Selected),
        };

        let gathered = self.gather.as_ref().map_or(0, Gather::count);
        let configuration = configuration.reserve_tile_buffers(gathered);
        let workers = configuration.workers() as usize;
        let team = grant.exact_team(runtime.cpu_client(), workers)?;
        team.bind(configuration.resources());
        let elements = usize::from(configuration.tile_n());

        let acquire = || {
            let held = HeldBlock::new(checkout_output(runtime, output, false)?);
            let (frame, ranks) =
                bind_scratch(runtime, self.executable.plan(), (configuration, gathered))?;
            Ok((held, frame, ranks))
        };

        let (mut held, _frame, ranks) = match storage {
            Storage::Production => runtime.retry_storage(acquire)?,
            Storage::Trial => acquire()?,
        };

        // SAFETY: fresh output and matching scratch are jointly bound before
        // numeric work and retained until every rank joins.
        let target = unsafe {
            held.allocation_mut()
                .as_mut_ptr()
                .add(self.layout.byte_offset())
                .cast::<f32>()
        };

        let job = TileJob {
            schedule,
            catalog: runtime.catalog(),
            inputs: &self.pointers,
            output: target,
            numel: self.layout.numel(),
            elements,
            ranks: &ranks,
            configuration,
            gather: self.tile_gather(),
        };

        if team.places_on_worker() {
            team.place_serial(|| job.run(0))?;
        } else {
            team.run(|rank| job.run(rank))?;
        }

        let failure = ranks
            .iter()
            .filter_map(|rank| {
                // SAFETY: all rank jobs joined; no writer remains.
                unsafe { *rank.failure.get() }
            })
            .min_by_key(|failure| (failure.operation, failure.hit.index));

        Ok(Launched {
            held,
            configuration,
            fallback,
            failure,
        })
    }
}

pub(super) fn execute(
    execution: &Execution,
    executable: &Executable,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    let inputs = snapshot_inputs(execution);
    let runtime = inputs.as_ref()[0].runtime();
    let owned;

    let output = if let Some(live) = live {
        live.as_ref()
    } else {
        let Destinations::One { value, .. } = &execution.destinations else {
            unreachable!("single region output");
        };
        owned = crate::execution::value::output_value(value).expect("observed region output");
        owned.as_ref()
    };

    let Some(run) = TiledRun::new(inputs.as_ref(), executable, output.layout())? else {
        let source = executable
            .plan()
            .fusion()
            .expect("guarded plans keep their source");
        return source_fallback(execution, (source, live));
    };
    let plan = OutputPlan::Borrow(output);
    let tuning = runtime.tuning();
    let (chosen, resolution) = choose(&run, (&plan, execution.is_tracked()));
    let (selection, follow) = (resolution.selection, resolution.follow);
    let sampled = matches!(follow, Follow::Sample(_)).then(|| tuning.now());

    let held = runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            chosen.workers() as usize,
            AdmissionPriority::Production,
        ),
        |grant| {
            // A measured winner that no longer fits the grant yields to the best
            // measured schedule of a smaller team before the analytical binding.
            let mut preferred = chosen;
            if !preferred.resources().fits_grant(grant.team_size())
                && let Some(pick) = tuning.ladder_pick(resolution.slot, grant.team_size())
            {
                preferred = pick;
            }

            let launched = run.launch(grant, (&plan, preferred, Storage::Production))?;
            let configuration = launched.configuration;

            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    KernelIdentity {
                        name: "interpreted_tile",
                        version: "1.0.0",
                    },
                    configuration,
                    (
                        configuration.workers(),
                        estimate_cost(CostInput::from_work(
                            configuration.workers(),
                            configuration.work(),
                            true,
                        )),
                        if launched.fallback == FallbackReason::Selected {
                            executable.plan().fallback
                        } else {
                            launched.fallback
                        },
                    ),
                )
                .with_selection(selection)
            });

            if let Some(failure) = launched.failure {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    failure.hit.to_string(),
                ));
            }

            Ok(launched.held)
        },
    )??;

    let span_nanos = sampled.map(|started| tuning.now().saturating_sub(started));
    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    output.install_state(StorageState::InTheClear(StorageBody::Unique(
        held.release(),
    )));
    execution.inputs.replace(Inputs::Empty);
    execution.state.set(ExecState::InTheClear);

    // Production has published; nothing below can change its result or its failure.
    if !matches!(follow, Follow::Nothing) {
        let subject = TrialSubject::tiled(&run, slice::from_ref(&plan));
        tuning.after_publication((follow, span_nanos), &subject);
    }

    Ok(())
}

/// Binds the shared recipe for the actual tile, team and gathered-input count.
/// The invocation retains its private frame until every rank joins.
pub(super) fn bind_scratch<'a>(
    runtime: &'a Runtime,
    plan: &'a Plan,
    (configuration, gathered): (KernelConfiguration, usize),
) -> Result<(RipTrack<'a>, Vec<RankState>), TensorError> {
    let schedule = plan.tiled.as_ref().expect("tiled schedule");
    let variant = schedule
        .configurations
        .iter()
        .position(|candidate| candidate.parameters() == configuration.parameters())
        .expect("bound finite scratch schedule");

    debug_assert!(gathered <= schedule.gather_slots);
    let recipe = variant * (schedule.gather_slots + 1) + gathered;
    debug_assert_eq!(
        configuration.resources().scratch_bytes(),
        plan.scratch[recipe].bytes() as u64
    );

    let frame = RipTrack::acquire(
        &plan.scratch[recipe],
        runtime.pool(),
        *runtime.cpu_device().expect("tiled CPU"),
    )?;

    let stride = schedule.scratch_slots + gathered;
    let ranks = (0..configuration.workers() as usize)
        .map(|rank| {
            let region = |slot: usize| {
                // SAFETY: each rank/slot is disjoint for its entire job, initialized only by
                // the tile body or gather that fills it. The team joins before Drop.
                unsafe { frame.region(rank * stride + slot) }
                    .expect("private tile slot")
                    .0
                    .cast::<f32>()
            };

            let mut scratch = [NonNull::<f32>::dangling().as_ptr(); 2];
            for (slot, pointer) in scratch.iter_mut().take(schedule.scratch_slots).enumerate() {
                *pointer = region(slot);
            }

            let mut gather = [NonNull::<f32>::dangling().as_ptr(); GATHER_MAX];
            for (slot, pointer) in gather.iter_mut().take(gathered).enumerate() {
                *pointer = region(schedule.scratch_slots + slot);
            }

            RankState {
                scratch,
                gather,
                failure: UnsafeCell::new(None),
            }
        })
        .collect();

    Ok((frame, ranks))
}
