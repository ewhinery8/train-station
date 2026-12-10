//! Explicit preparation of an executable on representative inputs: a single operation,
//! a tiled region or a compiled definition.

use std::rc::Rc;
use std::slice;
use std::sync::Arc;

use crate::consist::Consist;
use crate::error::TensorError;
use crate::execution::publish::{OutputPlan, input_span, input_spec};
use crate::execution::replay::OperationReplay;
use crate::execution::tiled::TiledRun;
use crate::execution::tiled::tuning::with_case;
use crate::execution::trial_subject::TrialSubject;
use crate::execution::value::{DeferredOutput, Value};
use crate::gradtrack::is_highball;
use crate::kernel::{ConfigurationQuery, KernelInput, KernelSignature, select_kernel};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::plan::{Executable, Extension};
use crate::runtime::{Call, Candidate, Runtime, TuningDecline};
use crate::tensor::Tensor;

/// Replays `executable` on `inputs` under the runtime's tuning policy and publishes
/// only a table record. The inputs, plan and gradient history are untouched.
///
/// A plain single operation, a tiled region and a compiled definition have tuning
/// keys. A physical-layout or native-code plan outside a compiled set is counted as an
/// unsupported decline and left on its analytical choice.
pub(crate) fn prepare_executable(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    inputs: &[&Tensor],
) -> Result<(), TensorError> {
    let plan = executable.plan();
    if plan.compiled().is_some() {
        return executable.prepare_variants(runtime, inputs);
    }

    if plan.physical.is_some()
        || matches!(plan.extension, Extension::Native(_) | Extension::Device(_))
    {
        runtime
            .tuning()
            .counters()
            .decline(TuningDecline::Unsupported);
        return Ok(());
    }

    if plan.tiled.is_some() {
        return prepare_tiled(runtime, executable, inputs);
    }

    if plan.source.is_some() || !matches!(plan.extension, Extension::None) {
        runtime
            .tuning()
            .counters()
            .decline(TuningDecline::Unsupported);
        return Ok(());
    }

    prepare_operation(runtime, executable, inputs)
}

/// A tiled region: every schedule of the plan's finite list on private output.
fn prepare_tiled(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    inputs: &[&Tensor],
) -> Result<(), TensorError> {
    let plan = executable.plan();
    let tuning = runtime.tuning();

    if !executable.is_current(runtime) {
        tuning.counters().decline(TuningDecline::Unsupported);
        return Ok(());
    }

    for input in inputs {
        Value::eval(input.value())?;
    }

    let values: Consist<Rc<Value>> = inputs
        .iter()
        .map(|input| Rc::clone(input.value()))
        .collect();

    let catalog = runtime.catalog();
    let spec = &plan.outputs()[0];
    let owned = DeferredOutput {
        dtype: catalog.lookup_dtype(spec.dtype).expect("validated dtype"),
        layout: spec.layout.clone(),
        device: *catalog
            .lookup_device(spec.device)
            .expect("validated device"),
    };

    let Some(run) = TiledRun::new(values.as_ref(), executable, &owned.layout)? else {
        tuning.counters().decline(TuningDecline::Unsupported);
        return Ok(());
    };

    let output = OutputPlan::Retained(&owned);
    let subject = TrialSubject::tiled(&run, slice::from_ref(&output));
    let tracked = is_highball() && inputs.iter().any(|input| input.track().is_some());
    let incumbent = Candidate::incumbent(0, plan.configuration());

    let prepared = with_case(&run, (&output, tracked), |case| {
        tuning.prepare(case, (incumbent, &subject));
    });
    if prepared.is_none() {
        tuning.counters().decline(TuningDecline::Unsupported);
    }

    Ok(())
}

/// A plain single operation.
fn prepare_operation(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    inputs: &[&Tensor],
) -> Result<(), TensorError> {
    let plan = executable.plan();
    let tuning = runtime.tuning();

    for input in inputs {
        Value::eval(input.value())?;
    }

    let spans: Consist<_> = inputs
        .iter()
        .map(|input| input_span(input.value()))
        .collect::<Result<_, _>>()?;
    let input_specs: Consist<_> = inputs
        .iter()
        .map(|input| input_spec(input.value()))
        .collect();

    let catalog = runtime.catalog();
    let owned: Vec<DeferredOutput> = plan
        .outputs()
        .iter()
        .map(|spec| DeferredOutput {
            dtype: catalog.lookup_dtype(spec.dtype).expect("validated dtype"),
            layout: spec.layout.clone(),
            device: *catalog
                .lookup_device(spec.device)
                .expect("validated device"),
        })
        .collect();
    let outputs: Vec<OutputPlan<'_>> = owned.iter().map(OutputPlan::Retained).collect();
    let output_specs: Vec<TensorSpec<&Layout>> =
        outputs.iter().map(|output| output.spec(runtime)).collect();
    let descriptor = catalog
        .operation(plan.operation())
        .expect("validated operation");

    let hardware = runtime.cpu_hardware();
    let hardware = &*hardware;
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .max(1) as u32;

    let signature = KernelSignature {
        inputs: input_specs.as_ref(),
        outputs: &output_specs,
        numerics: plan.numerics(),
    };

    let selected = if executable.is_current(runtime) {
        executable.selection()
    } else {
        select_kernel(
            catalog,
            (plan.operation(), executable.attributes()),
            ConfigurationQuery::new(signature, Some(hardware), worker_limit),
        )?
    };

    let call = Call {
        runtime,
        descriptor,
        operation: plan.operation(),
        attributes: executable.attributes(),
        signature,
        hardware,
        worker_limit: runtime.tuning().trial_limit(worker_limit),
        tracked: is_highball() && inputs.iter().any(|input| input.track().is_some()),
    };

    let input_calls: Consist<_> = input_specs
        .as_ref()
        .iter()
        .zip(spans.as_ref())
        .map(|(spec, (ptr, capacity))| {
            // SAFETY: the inputs were realized above and stay borrowed through this call.
            unsafe { KernelInput::new(*spec, *ptr, *capacity) }
        })
        .collect();

    let subject = TrialSubject::Operation(OperationReplay {
        runtime,
        attributes: executable.attributes(),
        numerics: plan.numerics(),
        inputs: input_calls.as_ref(),
        outputs: &outputs,
        aliases: descriptor.aliases(),
        exact: descriptor.identity().name == "compact",
    });

    let incumbent = Candidate::incumbent(selected.kernel_index, selected.configuration);
    tuning.prepare_call(&call, (incumbent, &subject));

    Ok(())
}
