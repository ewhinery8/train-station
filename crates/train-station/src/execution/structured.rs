//! Joined structured numeric work with all-or-nothing multi-output publication.
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::execution::publish::{
    HeldBlock, OutputPlan, Publication, checkout_output, input_span, input_spec, publish_output,
    snapshot_inputs, snapshot_outputs,
};
use crate::execution::value::{ExecState, Execution, Inputs, Value};
use crate::kernel::{
    CostInput, FallbackReason, KernelCall, KernelConfiguration, KernelInput, KernelOutput,
    SelectedPath, bind_configuration, estimate_cost,
};
use crate::memory::{Pool, StorageBody};
use crate::operation::Numerics;
use crate::plan::Extension;
use crate::plan::reduction::Structured;
use crate::runtime::{ClientId, CpuExecutor, DeviceInstance, ScopedNumeric};
use crate::{AdmissionPriority, AdmissionRequest, Executable, TensorError};

pub(super) fn execute(
    execution: &Execution,
    executable: &Executable,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    let Extension::Structured(schedule) = &executable.plan().extension else {
        unreachable!("structured plan")
    };

    let inputs = snapshot_inputs(execution);
    let inputs = inputs.as_ref();
    let runtime = inputs[0].runtime();

    let borrowed = match live {
        Some(value) if execution.single_destination() => Consist::One([OutputPlan::Borrow(value)]),
        _ => Consist::Empty,
    };

    let owned;
    let outputs = if borrowed.is_empty() {
        owned = snapshot_outputs(execution);
        owned.as_ref()
    } else {
        borrowed.as_ref()
    };

    let spans: Consist<_> = inputs
        .iter()
        .map(|value| input_span(value))
        .collect::<Result<_, _>>()?;
    let input_specs: Consist<_> = inputs.iter().map(|value| input_spec(value)).collect();
    let output_specs: Consist<_> = outputs.iter().map(|plan| plan.spec(runtime)).collect();

    let mut allocations = runtime.retry_storage(|| {
        outputs
            .iter()
            .map(|plan| checkout_output(runtime, plan, false).map(HeldBlock::new))
            .collect::<Result<Vec<_>, _>>()
    })?;

    let preferred = executable.plan().configuration();
    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            preferred.workers() as usize,
            AdmissionPriority::Production,
        ),
        |grant| {
            // The plan's own schedule runs exactly when the grant holds it, including a
            // force-only one; a smaller grant binds a complete compatible candidate and
            // the cost and path evidence describe that candidate.
            let (configuration, fallback, cost) =
                if preferred.resources().fits_grant(grant.team_size()) {
                    (preferred, FallbackReason::Selected, executable.plan().cost)
                } else {
                    let (configuration, fallback) = bind_configuration(
                        preferred,
                        &schedule.configurations,
                        (grant.team_size(), None),
                    )?;
                    let cost = estimate_cost(CostInput::from_work(
                        configuration.workers(),
                        configuration.work(),
                        true,
                    ));
                    (configuration, fallback, cost)
                };

            let exact = grant.exact_team(runtime.cpu_client(), configuration.workers() as usize)?;
            exact.bind(configuration.resources());

            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    schedule.identity(),
                    configuration,
                    (configuration.workers(), cost, fallback),
                )
            });

            let input_calls: Consist<_> = input_specs
                .as_ref()
                .iter()
                .zip(spans.as_ref())
                .map(|(spec, (ptr, capacity))| {
                    // SAFETY: initialized input spans remain leased until the joined call returns.
                    unsafe { KernelInput::new(*spec, *ptr, *capacity) }
                })
                .collect();

            let mut output_calls: Consist<_> = output_specs
                .as_ref()
                .iter()
                .zip(allocations.iter_mut())
                .map(|(spec, held)| {
                    let allocation = held.allocation_mut();
                    // SAFETY: fresh exclusive outputs cover the checked logical layouts.
                    unsafe {
                        KernelOutput::new(*spec, allocation.as_mut_ptr(), allocation.capacity())
                    }
                })
                .collect();

            let job = Job {
                schedule,
                inputs: input_calls.as_ref(),
                outputs: output_calls.as_mut(),
                configuration,
                cpu_features: runtime.cpu_features(),
                executor: runtime.cpu_executor(),
                client: runtime.cpu_client(),
                pool: runtime.pool(),
                device: *runtime.cpu_device().expect("CPU structured plan"),
            };

            if exact.places_on_worker() {
                exact.place_numeric(job)
            } else {
                let mut call = job.call().with_grant(&exact);
                schedule.run(&mut call)
            }
        },
    )??;

    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    let publication = Publication { execution, live };
    for (ordinal, held) in allocations.into_iter().enumerate() {
        publish_output(publication, ordinal, StorageBody::Unique(held.release()));
    }

    execution.inputs.replace(Inputs::Empty);
    execution.state.set(ExecState::InTheClear);
    Ok(())
}

struct Job<'a> {
    schedule: &'a Structured,
    inputs: &'a [KernelInput<'a>],
    outputs: &'a mut [KernelOutput<'a>],
    configuration: KernelConfiguration,
    cpu_features: crate::runtime::CpuFeatures,
    executor: &'a CpuExecutor,
    client: ClientId,
    pool: &'a Arc<Pool>,
    device: DeviceInstance,
}

impl<'a> Job<'a> {
    fn call(self) -> KernelCall<'a> {
        KernelCall::new(self.inputs, self.outputs, Numerics::STRICT)
            .with_cpu_features(self.cpu_features)
            .on_executor(self.executor)
            .for_client(self.client)
            .with_configuration(self.configuration)
            .with_pool(self.pool)
            .with_device(self.device)
    }
}
// SAFETY: immutable Send/Sync schedule; leased initialized inputs and disjoint exclusive
// outputs outlive the joined job. No Runtime, owner Rc, or grant crosses threads.
unsafe impl Send for Job<'_> {}
// SAFETY: numeric spans remain owned by the parked caller through completion and failure.
unsafe impl ScopedNumeric for Job<'_> {
    type Output = ();
    fn run(self) -> Result<(), TensorError> {
        let schedule = self.schedule;
        schedule.run(&mut self.call())
    }
}
