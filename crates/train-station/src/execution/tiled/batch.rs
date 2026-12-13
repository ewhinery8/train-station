//! Independent ready regions share disjoint ranks and one completion barrier.
use std::{cell::Cell, rc::Rc, sync::Arc};

use crate::consist::Consist;
use crate::execution::publish::{HeldBlock, OutputPlan, checkout_output, input_span};
use crate::execution::tiled::{RankState, TileJob, bind_scratch};
use crate::execution::value::{ExecState, Inputs, StorageState, UnwindGuard, Value};
use crate::kernel::{
    FallbackReason, KernelConfiguration, KernelIdentity, ResourceRequirements, SelectedPath,
    bind_configuration,
};
use crate::memory::{RipTrack, StorageBody};
use crate::plan::{Executable, automatic};
use crate::runtime::{AdmissionPriority, AdmissionRequest, TeamGrant};
use crate::{ErrorKind, Runtime, TensorError};

struct Prepared {
    value: Rc<Value>,
    executable: Arc<Executable>,
    inputs: Consist<Rc<Value>>,
    configuration: KernelConfiguration,
    fallback: FallbackReason,
}

/// Two bound regions sharing one team: storage, ranks and the unwind guards that
/// fail both recipes unless the batch publishes.
struct Batch<'a> {
    runtime: &'a Runtime,
    regions: &'a [Prepared; 2],
    bindings: Vec<BatchBinding<'a>>,
    guards: Vec<UnwindGuard>,
}

struct BatchBinding<'a> {
    output: *mut f32,
    pointers: Vec<*const f32>,
    held: HeldBlock,
    ranks: Vec<RankState>,
    _frame: RipTrack<'a>,
}

fn prepare(value: &Rc<Value>) -> Option<Prepared> {
    let (executable, inputs) = value
        .execution()?
        .planned_snapshot()
        .or_else(|| automatic(value))?;

    // This first batch schedule has no content failures or dependency work.
    // Fallible regions keep source-order invocation through `execute`.
    if executable.plan().failure().is_content_fallible()
        || executable
            .plan()
            .tiled
            .as_ref()
            .is_none_or(|schedule| schedule.guarded)
        || inputs.as_ref().iter().any(|input| !input.is_ready())
    {
        return None;
    }

    let cap = value
        .runtime()
        .cpu_executor()
        .client_worker_limit(value.runtime().cpu_client())
        / 2;

    let (configuration, fallback) = bind_configuration(
        executable.plan().configuration(),
        &executable.plan().tiled.as_ref()?.configurations,
        (cap, None),
    )
    .ok()?;

    Some(Prepared {
        value: Rc::clone(value),
        executable,
        inputs,
        configuration,
        fallback,
    })
}

/// Runs two independent ready regions on disjoint ranks of one existing team.
/// A smaller grant declines before any recipe/state change or body execution.
pub(in crate::execution) fn batch(
    first: &Rc<Value>,
    second: &Rc<Value>,
) -> Result<bool, TensorError> {
    if Rc::ptr_eq(first, second)
        || !first.runtime().same_owner(second.runtime())
        || first
            .runtime()
            .cpu_executor()
            .client_worker_limit(first.runtime().cpu_client())
            < 2
    {
        return Ok(false);
    }

    let Some(first) = prepare(first) else {
        return Ok(false);
    };
    let Some(second) = prepare(second) else {
        return Ok(false);
    };

    let regions = [first, second];
    if regions.iter().any(|region| !region.value.fusion_pending()) {
        return Ok(false);
    }

    let runtime = regions[0].value.runtime();
    // A later provider callback may have refreshed topology after the first
    // region was selected. Decline before replacing either original recipe.
    if regions
        .iter()
        .any(|region| !region.executable.is_current(runtime))
    {
        return Ok(false);
    }

    let requested: usize = regions
        .iter()
        .map(|region| region.configuration.workers() as usize)
        .sum();

    if requested
        > runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client())
    {
        return Ok(false);
    }

    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            requested,
            AdmissionPriority::Production,
        ),
        |grant| {
            if grant.team_size() < requested {
                return Ok(false);
            }

            let exact = grant.exact_team(runtime.cpu_client(), requested)?;
            let batch = Batch::bind(&regions, runtime)?;
            batch.run(&exact, requested)?;

            // Content-total registration promises no failures. Preserve a provider's
            // returned failure nevertheless, ordered by ordinary region traversal.
            if let Some(error) = batch.rank_failure() {
                batch.fail(&error);
                return Err(error);
            }

            batch.publish();
            Ok(true)
        },
    )?
}

impl<'a> Batch<'a> {
    /// Binds every region's storage, then installs the recipe-clearing unwind guards.
    fn bind(regions: &'a [Prepared; 2], runtime: &'a Runtime) -> Result<Self, TensorError> {
        let bindings = runtime.retry_storage(|| {
            regions
                .iter()
                .map(bind_region)
                .collect::<Result<Vec<_>, _>>()
        })?;

        let mut guards = Vec::with_capacity(2);
        for region in regions {
            let execution = region.value.execution().expect("region execution");
            execution.install_fusion(Arc::clone(&region.executable), region.inputs.clone());
            execution.recipe.set(None);
            execution.state.set(ExecState::Working);
            guards.push(UnwindGuard {
                execution: Rc::clone(execution),
                armed: Cell::new(true),
            });
        }

        Ok(Self {
            runtime,
            regions,
            bindings,
            guards,
        })
    }

    /// Runs both regions on disjoint ranks of the exact team; a team error fails both.
    fn run(&self, exact: &TeamGrant<'_>, requested: usize) -> Result<(), TensorError> {
        let mut scratch = 0;
        let jobs: Vec<_> = self
            .regions
            .iter()
            .zip(&self.bindings)
            .map(|(region, binding)| {
                let configuration = region.configuration;
                scratch += configuration.resources().scratch_bytes();

                TileJob {
                    schedule: region
                        .executable
                        .plan()
                        .tiled
                        .as_ref()
                        .expect("tiled batch"),
                    catalog: self.runtime.catalog(),
                    inputs: &binding.pointers,
                    output: binding.output,
                    numel: region.value.layout().numel(),
                    elements: configuration.tile_n().into(),
                    ranks: &binding.ranks,
                    configuration,
                    gather: None,
                }
            })
            .collect();

        exact.bind(ResourceRequirements::new(requested as u32).with_scratch(scratch, true));
        let result = exact.run(|rank| {
            let mut base = 0;
            for job in &jobs {
                if rank < base + job.ranks.len() {
                    job.run(rank - base);
                    break;
                }
                base += job.ranks.len();
            }
        });

        if let Err(error) = result {
            self.fail(&error);
            return Err(error);
        }

        Ok(())
    }

    /// The first provider failure in region order, smallest by operation then hit index.
    fn rank_failure(&self) -> Option<TensorError> {
        for binding in &self.bindings {
            let failure = binding
                .ranks
                .iter()
                .filter_map(|rank| {
                    // SAFETY: the shared team joined every rank before this read.
                    unsafe { *rank.failure.get() }
                })
                .min_by_key(|failure| (failure.operation, failure.hit.index));
            if let Some(failure) = failure {
                return Some(TensorError::new(
                    ErrorKind::Execution,
                    failure.hit.to_string(),
                ));
            }
        }

        None
    }

    fn fail(&self, error: &TensorError) {
        for guard in &self.guards {
            guard.execution.fail(error.clone());
            guard.armed.set(false);
        }
    }

    /// Installs each output as an in-the-clear value and records the selected path.
    fn publish(self) {
        let Self {
            runtime,
            regions,
            bindings,
            guards,
        } = self;

        for (region, binding) in regions.iter().zip(bindings) {
            region
                .value
                .install_state(StorageState::InTheClear(StorageBody::Unique(
                    binding.held.release(),
                )));
        }

        for (region, guard) in regions.iter().zip(&guards) {
            let configuration = region.configuration;
            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    KernelIdentity {
                        name: "interpreted_tile_batch",
                        version: "1.0.0",
                    },
                    configuration,
                    (
                        configuration.workers(),
                        region.executable.plan().cost,
                        region.fallback,
                    ),
                )
            });

            guard.execution.inputs.replace(Inputs::Empty);
            guard.execution.state.set(ExecState::InTheClear);
            guard.armed.set(false);
        }
    }
}

fn bind_region(region: &Prepared) -> Result<BatchBinding<'_>, TensorError> {
    let value = &region.value;
    let runtime = value.runtime();
    let configuration = region.configuration;

    let pointers = region
        .inputs
        .as_ref()
        .iter()
        .map(|input| {
            input_span(input).map(|(ptr, _)| {
                // SAFETY: immutable packed native input with validated initialized offset.
                unsafe { ptr.add(input.layout().byte_offset()).cast() }
            })
        })
        .collect::<Result<_, _>>()?;

    let mut held = HeldBlock::new(checkout_output(runtime, &OutputPlan::Borrow(value), false)?);

    // SAFETY: checked fresh packed output offset lies in this allocation.
    let output = unsafe {
        held.allocation_mut()
            .as_mut_ptr()
            .add(value.layout().byte_offset())
            .cast()
    };

    let (frame, ranks) = bind_scratch(runtime, region.executable.plan(), (configuration, 0))?;

    Ok(BatchBinding {
        output,
        pointers,
        held,
        ranks,
        _frame: frame,
    })
}
