//! Serialized physical dependencies over the existing source slots and kernel schedules.
use std::rc::Rc;

use crate::error::ErrorKind;
use crate::execution::candidate::PlacedKernel;
use crate::execution::publish::{HeldBlock, Publication, snapshot_inputs};
use crate::execution::value::{ExecState, Execution, Inputs, Value};
use crate::kernel::{
    ConfigurationQuery, CostInput, FallbackReason, KernelCall, KernelConfiguration, KernelIdentity,
    KernelInput, KernelOutput, KernelSignature, SelectedPath, WorkFacts, bind_configuration,
    bind_exact_configuration, estimate_cost,
};
use crate::memory::{AllocationRequest, NumaLocation};
use crate::operation::TensorSpec;
use crate::plan::{Executable, Plan, layout::Representation};
use crate::runtime::{AdmissionPriority, AdmissionRequest, MemoryKind};
use crate::{Runtime, TensorError};
use steps::PhysicalRun;

pub(super) fn execute(
    execution: &Execution,
    executable: &Executable,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    let inputs = snapshot_inputs(execution);
    let runtime = inputs.as_ref()[0].runtime();
    let source = executable.plan().fusion().expect("physical source");
    let publication = Publication { execution, live };

    if !executable.is_current(runtime) {
        binding::fallback(runtime, (source, inputs.as_ref()), publication)?;
    } else {
        walk(
            (runtime, execution),
            (executable.plan(), inputs.as_ref()),
            publication,
        )?;
    }

    execution.inputs.replace(Inputs::Empty);
    execution.state.set(ExecState::InTheClear);
    Ok(())
}

/// Binds the physical schedule and runs its nodes, or completes the source alternative
/// when storage binding fails.
fn walk(
    (runtime, execution): (&Runtime, &Execution),
    (plan, inputs): (&Plan, &[Rc<Value>]),
    publication: Publication<'_>,
) -> Result<(), TensorError> {
    let mut bindings = match binding::acquire(runtime, plan, inputs) {
        Ok(bindings) => bindings,
        Err(error) if error.kind() == ErrorKind::Allocation => {
            // Complete the already enumerated source/direct alternative before
            // any physical numeric work. No operation is replayed.
            let source = plan.fusion().expect("physical source");
            return binding::fallback(runtime, (source, inputs), publication);
        }
        Err(error) => return Err(error),
    };

    let mut run = PhysicalRun::new((runtime, execution), plan, inputs)?;

    for (ordinal, node) in run.source().nodes().iter().enumerate() {
        run.pack(&mut bindings, (ordinal, node))?;
        run.produce(&mut bindings, (ordinal, node))?;
        run.retire(&mut bindings, ordinal);
    }

    if execution.state.get() == ExecState::BadOrder {
        return Err(execution.cloned_failure());
    }

    run.retain(&mut bindings);
    run.publish(&mut bindings, publication);

    Ok(())
}

pub(super) fn checkout(
    runtime: &Runtime,
    spec: &TensorSpec,
    bytes: usize,
) -> Result<HeldBlock, TensorError> {
    let device = *runtime
        .catalog()
        .lookup_device(spec.device)
        .expect("checked CPU");

    let allocation = runtime.pool().checkout_unique_preferred(
        &AllocationRequest {
            kind: MemoryKind::Host,
            bytes,
            alignment: 64,
            device,
        },
        runtime
            .preferred_numa()
            .map_or(NumaLocation::Unknown, NumaLocation::Node),
    )?;
    allocation.bind_layout(&spec.layout, 4)?;

    Ok(HeldBlock::new(allocation))
}

/// # Safety
/// Exclusive backing covers every row and its pitch padding.
unsafe fn padding(output: *mut u8, representation: &Representation) {
    let columns = representation.spec.shape()[1] * 4;
    let pitch = representation.spec.layout.byte_strides()[0] as usize;

    for row in 0..representation.spec.shape()[0] {
        // SAFETY: validated exclusive whole-row allocation includes this gap.
        unsafe {
            output
                .add(row * pitch + columns)
                .write_bytes(0, pitch - columns);
        }
    }
}

/// # Safety
/// The initialized source obeys `spec`; exclusive output covers `representation`
/// and is aligned to `align_of::<f32>()` (the runtime pool provides64-byte alignment).
pub(super) unsafe fn prepare(
    (input, spec): (*const u8, &TensorSpec),
    output: *mut u8,
    representation: &Representation,
) {
    // SAFETY: same destination capacity/exclusivity contract.
    unsafe {
        padding(output, representation);
    }

    let source = &spec.layout;
    let pitch = representation.spec.layout.byte_strides()[0] as usize;
    for row in 0..spec.shape()[0] {
        let mut input = input
            .wrapping_add(source.byte_offset())
            .wrapping_offset((row as isize).wrapping_mul(source.byte_strides()[0]));

        for column in 0..spec.shape()[1] {
            // SAFETY: only layout-reachable initialized scalars are read, including
            // signed/zero strides. Unaligned effective pointers are supported.
            unsafe {
                output
                    .add(row * pitch + column * 4)
                    .cast::<f32>()
                    .write(input.cast::<f32>().read_unaligned());
            }
            input = input.wrapping_offset(source.byte_strides()[1]);
        }
    }
}

fn record(
    runtime: &Runtime,
    name: &'static str,
    (representation, capacity): (&Representation, usize),
) {
    runtime.record_selected_path(|| {
        let logical = representation.spec.layout.numel() as u64 * 4;
        debug_assert!(
            representation
                .alternatives
                .iter()
                .any(|cost| *cost != u64::MAX)
        );

        let bytes = if name == "physical_resident" {
            0
        } else {
            representation.bytes as u64
        };

        let configuration = KernelConfiguration::OPAQUE.with_work(WorkFacts::analytical(
            (0, logical, bytes, capacity as u64),
            (4, 1, 1),
            false,
        ));

        SelectedPath::capture(
            KernelIdentity {
                name,
                version: "1.0.0",
            },
            configuration,
            (
                1,
                estimate_cost(CostInput::from_work(1, configuration.work(), true)),
                FallbackReason::Selected,
            ),
        )
    });
}

/// Runs an already checked physical node using the ordinary placement contract.
pub(super) fn execute_bound(
    runtime: &Runtime,
    plan: &Plan,
    (inputs, outputs): (&[KernelInput<'_>], &mut [KernelOutput<'_>]),
) -> Result<(), TensorError> {
    let kernel = &runtime.catalog().kernels()[plan.kernel_index];

    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            plan.configuration.workers() as usize,
            AdmissionPriority::Production,
        )
        .with_preferred_numa(runtime.preferred_numa()),
        |grant| {
            let (configuration, fallback) =
                if let (_, Some(parameters)) = runtime.dispatch_mode().schedule_for(kernel) {
                    bind_exact_configuration(plan.configuration, parameters, grant.team_size())?
                } else if plan.configuration.resources().fits_grant(grant.team_size()) {
                    (plan.configuration, plan.fallback)
                } else {
                    let input_specs: Vec<_> = inputs.iter().map(KernelInput::spec).collect();
                    let output_specs: Vec<_> = outputs.iter().map(KernelOutput::spec).collect();
                    let hardware = runtime.cpu_hardware();
                    let candidates = kernel.configurations(
                        plan.attributes.as_any(),
                        ConfigurationQuery::new(
                            KernelSignature {
                                inputs: &input_specs,
                                outputs: &output_specs,
                                numerics: plan.numerics,
                            },
                            Some(&hardware),
                            grant.team_size() as u32,
                        ),
                    );
                    bind_configuration(
                        plan.configuration,
                        candidates.as_slice(),
                        (grant.team_size(), None),
                    )?
                };

            let exact = grant.exact_team(runtime.cpu_client(), configuration.workers() as usize)?;
            let input_calls: Vec<_> = inputs.to_vec();
            let mut output_calls: Vec<_> = outputs
                .iter_mut()
                .map(|output| {
                    let spec = output.spec();
                    let capacity = output.capacity();
                    // SAFETY: this scoped reborrow retains the same exclusive fresh
                    // physical output, with a lifetime ending before the grant joins.
                    unsafe { KernelOutput::new(spec, output.as_mut_ptr(), capacity) }
                })
                .collect();

            let inputs = input_calls.as_slice();
            let outputs = output_calls.as_mut_slice();

            exact.bind(configuration.resources());
            if exact.places_on_worker() {
                exact.place_numeric(PlacedKernel {
                    kernel,
                    attributes: plan.attributes.as_any(),
                    inputs,
                    outputs,
                    numerics: plan.numerics,
                    cpu_features: runtime.cpu_features(),
                    configuration,
                    executor: runtime.cpu_executor(),
                    client: runtime.cpu_client(),
                    pool: runtime.pool(),
                    device: runtime.cpu_device().copied(),
                })?;
            } else {
                let mut call = KernelCall::new(inputs, outputs, plan.numerics)
                    .with_cpu_features(runtime.cpu_features())
                    .on_executor(runtime.cpu_executor())
                    .for_client(runtime.cpu_client())
                    .with_grant(&exact)
                    .with_configuration(configuration)
                    .with_pool(runtime.pool());
                if let Some(device) = runtime.cpu_device().copied() {
                    call = call.with_device(device);
                }
                kernel.run(plan.attributes.as_any(), call)?;
            }

            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    plan.kernel,
                    configuration,
                    (
                        configuration.workers(),
                        estimate_cost(CostInput::from_work(
                            configuration.workers(),
                            configuration.work(),
                            true,
                        )),
                        fallback,
                    ),
                )
                .with_provider(kernel.provider())
            });

            Ok(())
        },
    )??;

    Ok(())
}

pub(super) mod binding;
mod steps;
#[cfg(test)]
mod tests;
pub(super) mod tiles;
