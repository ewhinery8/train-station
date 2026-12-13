//! Execution of registered device entries: fresh outputs, one submission whose last access
//! retains the entry, and publication only after that submission completed.
use std::rc::Rc;
use std::sync::Arc;

use crate::TensorError;
use crate::consist::Consist;
use crate::execution::candidate::{checkout_outputs, output_slots};
use crate::execution::device::{PendingCall, finish_dispatch};
use crate::execution::publish::{
    OutputPlan, Publication, bind_outputs, input_span, input_spec, publish_output, snapshot_inputs,
    snapshot_outputs,
};
use crate::execution::value::{ExecState, Execution, Inputs, Value};
use crate::kernel::{
    FallbackReason, KernelCall, KernelConfiguration, KernelInput, KernelOutcome, SelectedPath,
};
use crate::memory::StorageBody;
use crate::plan::{DeviceEntry, Executable, Extension};
use crate::runtime::SubmissionResources;

/// Resolves a legal device schedule before output checkout or submission. An empty
/// list means ordinal zero with `OPAQUE` resources, still subject to `admits(0, elements)`.
/// Generated calls bind no scratch or host team/barrier, so those requirements are
/// unsupported at every memory cap; no feasibility probe substitutes for owned backing.
pub(crate) fn admit_device_schedule(
    entry: &dyn DeviceEntry,
    ordinal: u8,
    elements: usize,
) -> Option<KernelConfiguration> {
    let configurations = entry.configurations();
    let configuration = if configurations.is_empty() && ordinal == 0 {
        KernelConfiguration::OPAQUE
    } else {
        *configurations.get(usize::from(ordinal))?
    };
    let resources = configuration.resources();

    (resources.workers() == 1
        && resources.scratch_bytes() == 0
        && !resources.needs_barrier()
        && entry.admits(ordinal, elements))
    .then_some(configuration)
}

pub(super) fn execute(
    execution: &Execution,
    executable: &Arc<Executable>,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    let plan = executable.plan();
    let Extension::Device(device) = &plan.extension else {
        unreachable!("generated device execution requires a device entry");
    };

    // Release every owner-cell borrow before calling extension code.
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

    let ordinal = execution.ordinal.get();
    let configuration = admit_device_schedule(
        device.entry.as_ref(),
        ordinal,
        outputs[0].spec(runtime).layout.numel(),
    )
    .ok_or_else(|| TensorError::catalog("generated device schedule is not admitted"))?;

    let input_specs: Consist<_> = inputs.iter().map(|value| input_spec(value)).collect();

    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    let mut allocations = output_slots(outputs, plan.aliases());
    runtime.retry_storage(|| {
        checkout_outputs(
            runtime,
            (outputs, plan.aliases()),
            (allocations.as_mut(), false, 0),
        )
    })?;

    let spans: Consist<_> = inputs
        .iter()
        .map(|value| input_span(value))
        .collect::<Result<_, _>>()?;
    let input_calls: Consist<_> = input_specs
        .as_ref()
        .iter()
        .zip(spans.as_ref())
        .map(|(spec, (ptr, capacity))| {
            // SAFETY: planned execution completed every predecessor, so the inputs are
            // initialized; core retains their owners through the returned last-access event.
            unsafe { KernelInput::new(*spec, *ptr, *capacity) }
        })
        .collect();

    let admission = runtime.admit_submission()?;
    let mut output_calls = bind_outputs(
        (runtime, outputs, plan.aliases()),
        (allocations.as_mut(), input_calls.as_ref()),
    );

    runtime.record_selected_path(|| {
        SelectedPath::capture(
            plan.kernel,
            configuration,
            (1, plan.cost, FallbackReason::Selected),
        )
    });

    let device_instance = outputs[0].device();
    let call = KernelCall::new(input_calls.as_ref(), output_calls.as_mut(), plan.numerics)
        .with_cpu_features(runtime.cpu_features())
        .with_configuration(configuration)
        .with_pool(runtime.pool())
        .on_executor(runtime.cpu_executor())
        .for_client(runtime.cpu_client())
        .with_device(device_instance);

    // A failure from here is terminal: nothing reruns and no fallback runs.
    let outcome = device.entry.run(call, ordinal)?;

    let KernelOutcome::Submitted(submission) = outcome else {
        // A completed launch publishes its fresh outputs directly.
        if execution.state.get() == ExecState::BadOrder {
            return Err(execution.cloned_failure());
        }

        let publication = Publication { execution, live };
        for (ordinal, held) in allocations.into_iter().enumerate() {
            let held = held.expect("fresh output allocation");
            publish_output(publication, ordinal, StorageBody::Unique(held.release()));
        }

        execution.inputs.replace(Inputs::Empty);
        execution.state.set(ExecState::InTheClear);
        return Ok(());
    };

    // The submission keeps the executable, and through it the entry's code and context,
    // alive until its last access completes, whatever evicts the compiled artifact.
    let mut resources = SubmissionResources::new();
    resources.retain(Arc::clone(executable));

    finish_dispatch(
        execution,
        (runtime, live),
        PendingCall {
            submission,
            allocations,
            inputs,
            aliases: plan.aliases(),
            resources,
            asynchronous: false,
            armed: true,
            admission: Some(admission),
        },
    )
}
