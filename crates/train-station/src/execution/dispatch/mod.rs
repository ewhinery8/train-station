//! Scoped kernel bindings and atomic publication of completed outputs.
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::error::TensorError;
use crate::execution::candidate::{Launch, checkout_outputs, output_slots};
use crate::execution::device::{PendingCall, finish_dispatch};
use crate::execution::publish::{
    HeldBlock, OutputPlan, Publication, input_span, input_spec, publish_output, shared_input,
    snapshot_inputs, snapshot_outputs,
};
use crate::execution::replay::OperationReplay;
use crate::execution::trial_subject::TrialSubject;
use crate::execution::value::{Destinations, ExecState, Execution, Inputs, Value, output_value};
use crate::kernel::{
    ConfigurationQuery, KernelInput, KernelOutcome, KernelSignature, SelectedSchedule,
};
use crate::layout::Layout;
use crate::memory::StorageBody;
use crate::operation::{
    CatalogOpId, InvocationAttributes, Numerics, OperationDescriptor, OutputAlias, TensorSpec,
};
use crate::plan::Executable;
use crate::runtime::{
    CPU_DEVICE, Call, Follow, HardwareSnapshot, Resolution, Runtime, Submission,
    SubmissionResources,
};

mod launch;

pub(super) fn execute_dispatch(
    execution: &Execution,
    invocation: (CatalogOpId, &InvocationAttributes, Numerics),
    binding: (Option<&Rc<Value>>, Option<&Arc<Executable>>),
) -> Result<(), TensorError> {
    let (live, executable) = binding;

    // Release every owner-cell borrow before calling extension code.
    let inputs = snapshot_inputs(execution);
    let inputs = inputs.as_ref();

    let output_owner;
    let runtime = match (inputs.first(), live) {
        (Some(input), _) => input.runtime(),
        (_, Some(output)) => output.runtime(),
        _ => {
            // Iterative realization of a constructor dependency has no explicit `live`.
            // Its consumer retains the output Value, which retains the captured runtime.
            let Destinations::One { value, .. } = &execution.destinations else {
                unreachable!("zero-input constructors have one output");
            };
            output_owner = output_value(value).expect("observed constructor output stays alive");
            output_owner.runtime()
        }
    };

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

    let descriptor = runtime
        .catalog()
        .operation(invocation.0)
        .expect("validated operation id");
    // The common arities build each spec in its slot of the list; an iterator would
    // move every spec there twice.
    let input_specs = match inputs {
        [only] => Consist::One([input_spec(only)]),
        [left, right] => Consist::Two([input_spec(left), input_spec(right)]),
        _ => Consist::gather(inputs.iter().map(|value| input_spec(value))),
    };
    let output_specs = match outputs {
        [only] => Consist::One([only.spec(runtime)]),
        _ => Consist::gather(outputs.iter().map(|plan| plan.spec(runtime))),
    };

    Dispatch {
        execution,
        runtime,
        descriptor,
        operation: invocation.0,
        attributes: invocation.1,
        signature: KernelSignature {
            inputs: input_specs.as_ref(),
            outputs: output_specs.as_ref(),
            numerics: invocation.2,
        },
        inputs,
        outputs,
        live,
        executable,
    }
    .run()
}

/// One dispatched call: its owner, its operation and the operands it reads and writes.
struct Dispatch<'a> {
    execution: &'a Execution,
    runtime: &'a Runtime,
    descriptor: &'a OperationDescriptor,
    operation: CatalogOpId,
    attributes: &'a InvocationAttributes,
    signature: KernelSignature<'a>,
    inputs: &'a [Rc<Value>],
    outputs: &'a [OutputPlan<'a>],
    live: Option<&'a Rc<Value>>,
    executable: Option<&'a Arc<Executable>>,
}

/// Executor facts a schedule is selected against.
#[derive(Clone, Copy)]
struct Site<'a> {
    hardware: &'a HardwareSnapshot,
    worker_limit: u32,
}

/// The chosen schedule with the bindings a launch runs it on.
struct Bound<'a> {
    selected: &'a SelectedSchedule<'a>,
    resolution: &'a Resolution,
    site: Site<'a>,
    launch: &'a Launch<'a>,
    inputs: &'a [KernelInput<'a>],
}

impl<'a> Dispatch<'a> {
    fn run(&self) -> Result<(), TensorError> {
        let runtime = self.runtime;
        let hardware = runtime.cpu_hardware();
        let site = Site {
            hardware: &hardware,
            worker_limit: runtime
                .cpu_executor()
                .client_worker_limit(runtime.cpu_client())
                .max(1) as u32,
        };

        // The schedule stays where selection returned it; `?` would move it.
        let mut selected = self.analytical(site);
        let selected = match &mut selected {
            Ok(selected) => selected,
            Err(error) => return Err(error.clone()),
        };
        let tuning = runtime.tuning();
        // The call is built only when tuning is enabled and the work clears the gate.
        let resolution = tuning.resolve(|| self.tuning_call(site), selected);

        if self.execution.state.get() == ExecState::BadOrder {
            return Err(self.execution.cloned_failure());
        }

        let aliases = self.descriptor.aliases();
        let exact = self.descriptor.identity().name == "compact";
        let sampled = matches!(resolution.follow, Follow::Sample(_)).then(|| tuning.now());
        let scratch = selected.configuration.resources().scratch_bytes();

        let mut allocations = output_slots(self.outputs, aliases);
        self.checkout(allocations.as_mut(), (exact, scratch))?;

        let device = match self.outputs.first() {
            Some(plan) => Some(plan.device_ref()),
            None => self.inputs.first().map(|value| value.device()),
        };
        let foreign = device.is_some_and(|device| !device.identity().same_as(CPU_DEVICE));
        let asynchronous = foreign
            && self.descriptor.effects().is_pure()
            && !self.outputs.is_empty()
            && selected.kernel.accepts_dependencies()
            && device.is_some_and(|device| runtime.catalog().device_accepts_dependencies(*device));

        let dependencies = self.settle_inputs(asynchronous)?;
        let input_calls = self.bind_inputs()?;
        let launch = Launch {
            device,
            runtime,
            kernel: selected.kernel,
            attributes: self.attributes.as_any(),
            numerics: self.signature.numerics,
        };
        let bound = Bound {
            selected,
            resolution: &resolution,
            site,
            launch: &launch,
            inputs: input_calls.as_ref(),
        };

        let admission = if foreign {
            Some(runtime.admit_submission()?)
        } else {
            None
        };
        let outcome = if foreign {
            self.launch_foreign(&bound, (allocations.as_mut(), dependencies.as_ref()))?
        } else {
            self.launch_cpu(&bound, allocations.as_mut())?
        };

        if let KernelOutcome::Submitted(submission) = outcome {
            return finish_dispatch(
                self.execution,
                (runtime, self.live),
                PendingCall {
                    submission,
                    allocations,
                    inputs: self.inputs,
                    aliases,
                    resources: self.retained(dependencies),
                    asynchronous,
                    armed: true,
                    admission,
                },
            );
        }

        let span_nanos = sampled.map(|started| tuning.now().saturating_sub(started));
        self.complete(allocations.as_mut())?;

        // Production has published; nothing below can change its result or its failure.
        if !matches!(resolution.follow, Follow::Nothing) {
            self.follow((resolution.follow, span_nanos), (bound.inputs, exact));
        }

        Ok(())
    }

    /// The analytical schedule: the compiled plan's when it was selected against this
    /// site, otherwise the owner's memo of this signature.
    #[inline]
    fn analytical(&self, site: Site<'_>) -> Result<SelectedSchedule<'a>, TensorError> {
        if let Some(executable) = self.executable.filter(|executable| {
            executable.plan().hardware_epoch() == site.hardware.epoch()
                && executable.plan().worker_limit() == site.worker_limit
        }) {
            return Ok(executable.selection());
        }

        self.runtime.selection_memo().select(
            self.runtime.catalog(),
            (self.operation, self.attributes.as_any()),
            ConfigurationQuery::new(self.signature, Some(site.hardware), site.worker_limit),
        )
    }

    fn tuning_call<'s>(&'s self, site: Site<'s>) -> Call<'s> {
        Call {
            runtime: self.runtime,
            descriptor: self.descriptor,
            operation: self.operation,
            attributes: self.attributes.as_any(),
            signature: self.signature,
            hardware: site.hardware,
            worker_limit: self.runtime.tuning().trial_limit(site.worker_limit),
            tracked: self.execution.is_tracked(),
        }
    }

    /// The success path is the ordinary checkout; only a real allocation failure
    /// releases optional ownership and tries the same reservation once more.
    #[inline]
    fn checkout(
        &self,
        slots: &mut [Option<HeldBlock>],
        (exact, scratch): (bool, u64),
    ) -> Result<(), TensorError> {
        let plans = (self.outputs, self.descriptor.aliases());

        match checkout_outputs(self.runtime, plans, (&mut *slots, exact, scratch)) {
            Err(error) if self.runtime.reclaim_optional(&error) => {
                checkout_outputs(self.runtime, plans, (slots, exact, scratch))
            }
            result => result,
        }
    }

    /// Waits for pending inputs, or hands their submissions to a kernel that orders
    /// its own work after them.
    #[inline]
    fn settle_inputs(&self, asynchronous: bool) -> Result<Consist<Submission>, TensorError> {
        if asynchronous {
            return Ok(self
                .inputs
                .iter()
                .filter_map(|input| input.dependency())
                .collect());
        }

        for input in self.inputs {
            input.finish_pending()?;
        }

        Ok(Consist::Empty)
    }

    /// One kernel binding per input. The first input that is not ready fails the call.
    /// The common arities build each binding in its slot of the list.
    #[inline(always)]
    fn bind_inputs(&self) -> Result<Consist<KernelInput<'a>>, TensorError> {
        match (self.inputs, self.signature.inputs) {
            ([only], [spec]) => Ok(Consist::One([bind_input(*spec, input_span(only)?)])),
            ([left, right], [first, second]) => {
                let (left, right) = (input_span(left)?, input_span(right)?);
                Ok(Consist::Two([
                    bind_input(*first, left),
                    bind_input(*second, right),
                ]))
            }
            (inputs, specs) => {
                let mut unready = None;
                let bound = Consist::gather(inputs.iter().zip(specs).map_while(|(value, spec)| {
                    match input_span(value) {
                        Ok(span) => Some(bind_input(*spec, span)),
                        Err(error) => {
                            unready = Some(error);
                            None
                        }
                    }
                }));

                match unready {
                    Some(error) => Err(error),
                    None => Ok(bound),
                }
            }
        }
    }

    /// Owners a submitted call keeps alive until it retires.
    #[inline(never)]
    fn retained(&self, dependencies: Consist<Submission>) -> SubmissionResources {
        let mut resources = SubmissionResources::new();
        resources.retain(self.attributes.clone());

        for dependency in dependencies {
            resources.retain(dependency);
        }
        if let Some(executable) = self.executable {
            resources.retain(Arc::clone(executable));
        }

        resources
    }

    /// Finishes a call its kernel completed inline: publishes the outputs and releases
    /// the inputs.
    #[inline]
    fn complete(&self, allocations: &mut [Option<HeldBlock>]) -> Result<(), TensorError> {
        // A callback may catch a reentry error; it cannot resurrect the poisoned call.
        if self.execution.state.get() == ExecState::BadOrder {
            return Err(self.execution.cloned_failure());
        }

        if let Err(error) = self.publish(allocations) {
            // Unpublished blocks return before any other owner drops.
            allocations.iter_mut().for_each(|slot| *slot = None);
            return Err(error);
        }

        self.execution.inputs.replace(Inputs::Empty);
        self.execution.state.set(ExecState::InTheClear);

        Ok(())
    }

    /// Publishes every output: a fresh block as unique storage, an alias as a shared lease.
    #[inline]
    fn publish(&self, allocations: &mut [Option<HeldBlock>]) -> Result<(), TensorError> {
        let publication = Publication {
            execution: self.execution,
            live: self.live,
        };
        let aliases = self.descriptor.aliases();

        for (ordinal, (allocation, alias)) in allocations.iter_mut().zip(aliases).enumerate() {
            let body = match allocation.take() {
                Some(held) => StorageBody::Unique(held.release()),
                None => {
                    let OutputAlias::ViewOf { input } = *alias else {
                        unreachable!("validated alias")
                    };
                    StorageBody::Shared(shared_input(&self.inputs[input as usize])?)
                }
            };

            publish_output(publication, ordinal, body);
        }

        Ok(())
    }

    /// Gives tuning the published call: one timing sample or one trial step.
    #[inline(never)]
    fn follow(&self, outcome: (Follow, Option<u64>), (inputs, exact): (&[KernelInput<'_>], bool)) {
        let subject = TrialSubject::Operation(OperationReplay {
            runtime: self.runtime,
            attributes: self.attributes.as_any(),
            numerics: self.signature.numerics,
            inputs,
            outputs: self.outputs,
            aliases: self.descriptor.aliases(),
            exact,
        });

        self.runtime.tuning().after_publication(outcome, &subject);
    }
}

/// Binds one input for a kernel. `span` is [`input_span`] of the value `spec` describes.
#[inline(always)]
fn bind_input<'a>(spec: TensorSpec<&'a Layout>, span: (*const u8, usize)) -> KernelInput<'a> {
    // SAFETY: completed inputs are initialized. Opted-in device kernels
    // receive every pending predecessor and must wait before input access.
    // Core retains allocation owners through the returned last-access event.
    unsafe { KernelInput::new(spec, span.0, span.1) }
}
