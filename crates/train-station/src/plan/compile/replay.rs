//! Replaying a compiled application's variants and its complete source on fresh outputs.
use crate::consist::Consist;
use crate::error::{ErrorKind, TensorError};
use crate::execution::{
    Compare, DeferredOutput, Fault, Referent, Retained, TrialRun, bind_executable_with,
    tensor_spans,
};
use crate::layout::Layout;
use crate::memory::{AllocationRequest, payload_alignment};
use crate::operation::TensorSpec;
use crate::plan::Executable;
use crate::plan::compile::device::schedule;
use crate::plan::compile::select::{Selected, check};
use crate::plan::compile::variants::VariantSet;
use crate::plan::region::bind_nodes;
use crate::runtime::{AdmissionPriority, AdmissionRequest, Candidate, MemoryKind, Runtime};
use crate::tensor::Tensor;

/// The variants and the source as replayable trials of one compiled application.
pub(crate) struct VariantReplay<'a> {
    pub(crate) owner: &'a Runtime,
    pub(crate) root: &'a Executable,
    pub(crate) inputs: &'a [&'a Tensor],
    /// The production outputs of this call, when there are any.
    pub(crate) published: &'a [Tensor],
    output_bytes: u64,
    scratch_bytes: Option<u64>,
}

pub(in crate::plan) fn fault(error: &TensorError) -> Fault {
    if error.kind() == ErrorKind::Allocation {
        Fault::Memory
    } else {
        Fault::Failed
    }
}

/// Host quotes include the shared pool classes and any VM padding, so they also
/// conservatively cover device and pinned requests using those same classes.
fn output_charge(owner: &Runtime, spec: TensorSpec<&Layout>) -> Option<u64> {
    let catalog = owner.catalog();
    let dtype = catalog.dtype(catalog.lookup_dtype(spec.dtype)?)?;
    let bytes = spec.layout.checkout_bytes(dtype.width());
    let device = *catalog.lookup_device(spec.device)?;
    let request = AllocationRequest {
        bytes,
        alignment: payload_alignment(bytes, dtype.alignment()),
        device,
        kind: MemoryKind::for_device(device),
    };

    u64::try_from(owner.pool().checkout_charge(&request).ok()?).ok()
}

impl<'a> VariantReplay<'a> {
    /// Binds only metadata. Overflow or an unprovable footprint refuses replay before
    /// any source execution, device wait or observation allocation.
    pub(in crate::plan) fn new(
        root: &'a Executable,
        (owner, inputs): (&'a Runtime, &'a [&'a Tensor]),
        (published, selected): (&'a [Tensor], &Selected),
    ) -> Self {
        let set = root.plan.compiled().expect("a compiled artifact");
        let variant = &set.variants[selected.index];

        let output_bytes = variant
            .executable
            .plan
            .outputs
            .iter()
            .try_fold(0u64, |total, spec| {
                let layout = selected.layout.as_ref().unwrap_or(&spec.layout);
                let width = owner
                    .catalog()
                    .dtype(owner.catalog().lookup_dtype(spec.dtype)?)?
                    .width();
                total.checked_add(u64::try_from(layout.checkout_bytes(width)).ok()?)
            });

        let specs = inputs
            .iter()
            .map(|input| {
                TensorSpec::new(
                    input.dtype().identity(),
                    input.layout().clone(),
                    input.device().identity(),
                )
            })
            .collect();

        let scratch_bytes = bind_nodes(&set.definition, specs).ok().and_then(|binding| {
            // Counting every source output is conservative across branches, aliases
            // and last-use retirement. Kernel workspace remains subject to the pool cap.
            let source_bytes = binding.region(&set.definition).specs()[inputs.len()..]
                .iter()
                .try_fold(0u64, |total, spec| {
                    total.checked_add(output_charge(owner, spec.as_borrowed())?)
                })?;

            let outputs =
                variant
                    .executable
                    .plan
                    .outputs
                    .iter()
                    .try_fold(0u64, |total, spec| {
                        let layout = selected.layout.as_ref().unwrap_or(&spec.layout);
                        total.checked_add(output_charge(
                            owner,
                            TensorSpec::new(spec.dtype, layout, spec.device),
                        )?)
                    })?;

            let working = source_bytes.max(outputs);

            // Retained reference plus the current private outputs. A device readback
            // also holds pinned staging and the host comparison output simultaneously.
            let copies = if inputs
                .iter()
                .any(|input| input.device().memory_domain() != crate::runtime::MemoryDomain::Host)
            {
                3
            } else {
                1
            };

            working.checked_add(outputs.checked_mul(copies)?)
        });

        Self {
            owner,
            root,
            inputs,
            published,
            output_bytes: output_bytes.unwrap_or(u64::MAX),
            scratch_bytes,
        }
    }

    #[inline]
    pub(crate) const fn runtime(&self) -> &Runtime {
        self.owner
    }

    #[inline]
    pub(crate) const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    #[inline]
    pub(crate) const fn scratch_bytes(&self) -> Option<u64> {
        self.scratch_bytes
    }

    /// Bytes of every output block, for the size classes a session leaves behind: the
    /// published outputs when there are some, else the total of one trial's outputs.
    pub(crate) fn output_sizes(&self) -> Vec<usize> {
        if self.device_resident() {
            // Trial blocks of a device live in the device's pool, not the host classes.
            return Vec::new();
        }

        match tensor_spans(self.published) {
            Some(spans) if !spans.is_empty() => spans.iter().map(|(_, bytes)| *bytes).collect(),
            _ => vec![self.output_bytes as usize],
        }
    }

    /// Whether the compiled application's operands live outside host memory: its trials
    /// are timed with a device fence and compared on host copies.
    pub(crate) fn device_resident(&self) -> bool {
        self.inputs
            .iter()
            .any(|input| input.device().memory_domain() != crate::runtime::MemoryDomain::Host)
    }

    /// Original per-node output, independent of production's selected replacements.
    pub(crate) fn referent(&self) -> Option<Referent> {
        let run = self.run(&Candidate::SOURCE, Compare::Keep).ok()?;
        let nanos = run.nanos.saturating_add(run.validation_nanos);
        run.kept.map(|kept| Referent::made(kept, nanos))
    }

    /// Runs the candidate's variant (or the source) once on fresh outputs under a
    /// tuning-priority grant, timed from binding to team join. The variant's guards are
    /// checked again exactly as selection checks them. Keeping the source produces
    /// the independent reference; timed source candidates use ordinary policy.
    ///
    /// # Errors
    ///
    /// [`Fault`] when the grant is short, the guards no longer admit the variant,
    /// storage cannot be had or the run fails.
    pub(crate) fn run(
        &self,
        candidate: &Candidate,
        compare: Compare<'_>,
    ) -> Result<TrialRun, Fault> {
        let runtime = self.owner;
        let set = self.root.plan.compiled().expect("a compiled artifact");

        let chosen = if candidate.is_source() {
            None
        } else {
            let admitted = check(set, candidate.kernel_index as usize, (runtime, self.inputs))
                .map_err(|_| Fault::Unfit)?;
            Some(schedule(set, admitted, &candidate.configuration).ok_or(Fault::Unfit)?)
        };

        if self.device_resident() {
            // Source dispatch and readback's host copy inherit this tuning-priority
            // grant instead of acquiring fresh production-priority CPU work.
            let request = AdmissionRequest::new(runtime.cpu_client(), 1, AdmissionPriority::Tuning);
            return runtime
                .cpu_executor()
                .scoped_with(request, |_| self.run_device((set, chosen), compare))
                .map_err(|_| Fault::Unfit)?;
        }

        let workers = chosen.as_ref().map_or_else(
            || {
                set.variants
                    .iter()
                    .map(|variant| variant.executable.plan.configuration.workers())
                    .max()
                    .unwrap_or(1)
            },
            |selected| {
                set.variants[selected.index]
                    .executable
                    .plan
                    .configuration
                    .workers()
            },
        ) as usize;

        // A variant is timed only on the team it was sized for; the source runs
        // whatever its own operations are granted.
        let exact_team = chosen.is_some();
        let clock = runtime.tuning_clock();
        let started = clock();

        // The source run is the one trial team not drawn from the filtered shortlist.
        let workers = runtime.tuning().trial_limit(workers.max(1) as u32) as usize;
        let request =
            AdmissionRequest::new(runtime.cpu_client(), workers, AdmissionPriority::Tuning);

        let outputs = runtime
            .cpu_executor()
            .scoped_with(request, |grant| {
                if exact_team && grant.team_size() < workers {
                    return Err(Fault::Unfit);
                }
                match chosen {
                    Some(selected) => run_variant((runtime, set), self.inputs, selected),
                    None if matches!(compare, Compare::Keep) => {
                        run_source(set, runtime, self.inputs)
                    }
                    None => run_ordinary(set, runtime, self.inputs),
                }
                .map_err(|error| fault(&error))
            })
            .map_err(|_| Fault::Unfit)??;

        #[cfg(test)]
        crate::runtime::after_trial(candidate, &tensor_spans(&outputs).unwrap_or_default());

        let finished = clock();
        let nanos = finished.saturating_sub(started);
        let spans = tensor_spans(&outputs).ok_or(Fault::Failed)?;

        let matches = match compare {
            Compare::Against(reference) => reference.matches(&spans),
            Compare::Skip | Compare::Keep => true,
        };

        let validation_nanos = clock().saturating_sub(finished);

        let kept = if matches!(compare, Compare::Keep) {
            Some(Retained::of_outputs(outputs).ok_or(Fault::Failed)?)
        } else {
            None
        };

        Ok(TrialRun {
            nanos,
            validation_nanos,
            matches,
            kept,
        })
    }
}

/// Runs one admitted variant to completion on fresh deferred outputs.
pub(in crate::plan) fn run_variant(
    (owner, set): (&Runtime, &VariantSet),
    inputs: &[&Tensor],
    selected: Selected,
) -> Result<Vec<Tensor>, TensorError> {
    let chosen = &set.variants[selected.index];
    let variant = &chosen.executable;

    let outputs = match selected.layout {
        Some(layout) => Consist::One([DeferredOutput {
            dtype: chosen.outputs[0].0,
            layout,
            device: chosen.outputs[0].1,
        }]),
        None => variant
            .plan
            .outputs
            .iter()
            .zip(chosen.outputs.iter())
            .map(|(spec, &(dtype, device))| DeferredOutput {
                dtype,
                layout: spec.layout.clone(),
                device,
            })
            .collect(),
    };

    let outputs: Vec<_> =
        bind_executable_with(variant, (owner, inputs), (outputs, selected.ordinal))
            .into_iter()
            .map(Tensor::from_value)
            .collect();

    for output in &outputs {
        output.eval()?;
    }

    Ok(outputs)
}

/// Original ordered nodes, with automatic rediscovery and gradient recording off.
pub(in crate::plan) fn run_source(
    set: &VariantSet,
    owner: &Runtime,
    inputs: &[&Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    owner.without_fusion(|| {
        crate::gradtrack::dark_territory(|| set.definition.apply_unfused(owner, inputs))
    })
}

/// Complete ordinary-policy application, retained as a timed incumbent.
pub(in crate::plan) fn run_ordinary(
    set: &VariantSet,
    owner: &Runtime,
    inputs: &[&Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    set.definition.apply_admitted(owner, inputs)
}
