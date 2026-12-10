//! Execution of registered native entries: fresh outputs, one admitted worker, and
//! publication only after the entry returned `Ok`.
use std::rc::Rc;

use crate::consist::Consist;
use crate::execution::publish::{
    HeldBlock, OutputPlan, Publication, checkout_output, input_span, input_spec, publish_output,
    snapshot_inputs, snapshot_outputs,
};
use crate::execution::value::{ExecState, Execution, Inputs, Value};
use crate::kernel::{
    FallbackReason, KernelConfiguration, KernelIdentity, KernelInput, KernelOutput, SelectedPath,
};
use crate::memory::StorageBody;
use crate::plan::{Extension, NativeEntry};
use crate::runtime::ScopedNumeric;
use crate::{AdmissionPriority, AdmissionRequest, Executable, TensorError};

pub(super) fn execute(
    execution: &Execution,
    executable: &Executable,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    let Extension::Native(native) = &executable.plan().extension else {
        unreachable!("generated execution requires a native entry");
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

    let spans: Consist<_> = inputs
        .iter()
        .map(|value| input_span(value))
        .collect::<Result<_, _>>()?;
    let input_specs: Consist<_> = inputs.iter().map(|value| input_spec(value)).collect();
    let output_specs: Consist<_> = outputs.iter().map(|plan| plan.spec(runtime)).collect();

    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    let mut allocations = runtime.retry_storage(|| {
        outputs
            .iter()
            .map(|plan| checkout_output(runtime, plan, false).map(HeldBlock::new))
            .collect::<Result<Vec<_>, _>>()
    })?;
    let configuration = KernelConfiguration::OPAQUE;
    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(runtime.cpu_client(), 1, AdmissionPriority::Production),
        |grant| {
            let exact = grant.exact_team(runtime.cpu_client(), 1)?;
            exact.bind(configuration.resources());

            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    KernelIdentity {
                        name: "generated_native",
                        version: "1.0.0",
                    },
                    configuration,
                    (1, executable.plan().cost, FallbackReason::Selected),
                )
            });

            let input_calls: Consist<_> = input_specs
                .as_ref()
                .iter()
                .zip(spans.as_ref())
                .map(|(spec, (ptr, capacity))| {
                    // SAFETY: input realization established initialized scalars; the
                    // input values stay in `inputs` through this synchronous call.
                    unsafe { KernelInput::new(*spec, *ptr, *capacity) }
                })
                .collect();

            let mut output_calls: Consist<_> = output_specs
                .as_ref()
                .iter()
                .zip(allocations.iter_mut())
                .map(|(spec, held)| {
                    let allocation = held.allocation_mut();
                    // SAFETY: the fresh allocation covers the validated output layout and
                    // is exclusively held until publication.
                    unsafe {
                        KernelOutput::new(*spec, allocation.as_mut_ptr(), allocation.capacity())
                    }
                })
                .collect();

            let job = NativeJob {
                entry: &*native.entry,
                inputs: input_calls.as_ref(),
                outputs: output_calls.as_mut(),
            };

            if exact.places_on_worker() {
                exact.place_numeric(job)
            } else {
                ScopedNumeric::run(job)
            }
        },
    )??;

    // A callback may catch a reentry error; it cannot resurrect the poisoned call.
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

struct NativeJob<'a> {
    entry: &'a dyn NativeEntry,
    inputs: &'a [KernelInput<'a>],
    outputs: &'a mut [KernelOutput<'a>],
}

// SAFETY: the owner parks until the worker finishes; input leases and fresh output
// allocations outlive the join; outputs are exclusive; the entry is Send + Sync and no
// owner `Rc`, `Cell`, `Runtime` or grant is moved.
unsafe impl Send for NativeJob<'_> {}

// SAFETY: same joined-placement contract as `Send`; the entry's own contract bounds
// reads to layout-reachable spans and requires every output element be written.
unsafe impl ScopedNumeric for NativeJob<'_> {
    type Output = ();
    fn run(self) -> Result<(), TensorError> {
        self.entry.run(self.inputs, self.outputs)
    }
}
