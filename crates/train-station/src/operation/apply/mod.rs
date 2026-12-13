//! Public operation validation and immutable invocation capture.
use std::any::TypeId;
use std::fmt::Write;
use std::mem;
use std::rc::Rc;

use crate::consist::Consist;
use crate::dtype::CatalogDtypeId;
use crate::error::{ErrorKind, TensorError};
use crate::execution::{DeferredOutput, Value, realize_invocation};
use crate::gradtrack::{is_highball, record_operation};
use crate::layout::Layout;
use crate::operation::{
    FromTensors, InferredOutputs, InvocationAttributes, Operation, OperationDescriptor,
    OutputAlias, Promotion, RankConstraint, TensorSpec,
};
use crate::runtime::{
    Catalog, DeferralPolicy, DeviceIdentity, DeviceInstance, DeviceLabel, Runtime,
};
use crate::tensor::Tensor;

pub(crate) fn apply_operation<O: Operation>(
    operation: O,
    tensors: &[&Tensor],
) -> Result<O::Output, TensorError>
where
    O::Output: FromTensors,
{
    let runtime = tensors[0].value().runtime();
    apply_in_runtime(operation, tensors, runtime)
}

pub(crate) fn apply_in_runtime<O: Operation>(
    operation: O,
    tensors: &[&Tensor],
    runtime: &Runtime,
) -> Result<O::Output, TensorError>
where
    O::Output: FromTensors,
{
    capture_operation(operation, tensors, runtime)
        .map_err(|error| input_error::<O>(runtime, tensors, error))
}

// Metadata is inspected and formatted only after admission or capture fails.
#[cold]
fn input_error<O: Operation>(
    runtime: &Runtime,
    tensors: &[&Tensor],
    error: TensorError,
) -> TensorError {
    let name = runtime
        .catalog()
        .operation_for::<O>()
        .map_or(std::any::type_name::<O>(), |descriptor| {
            descriptor.identity().name
        });

    describe_input_error(
        name,
        tensors.iter().map(|tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout(),
                tensor.device().identity(),
            )
        }),
        error,
    )
}

#[cold]
pub(crate) fn describe_input_error<'a>(
    name: &str,
    inputs: impl IntoIterator<Item = TensorSpec<&'a Layout>>,
    error: TensorError,
) -> TensorError {
    let mut message = format!("{name}(): {}", error.message());
    let inputs: Vec<TensorSpec<&Layout>> = inputs.into_iter().collect();
    let devices: Vec<DeviceIdentity> = inputs.iter().map(|spec| spec.device).collect();
    // Devices are named only when they can explain the failure.
    let shows_devices =
        error.kind() == ErrorKind::Device || devices.windows(2).any(|pair| pair[0] != pair[1]);

    for (ordinal, spec) in inputs.iter().enumerate() {
        write!(
            message,
            "; input {ordinal}: shape {:?}, dtype {}",
            spec.shape(),
            spec.dtype.name,
        )
        .expect("writing to a String is infallible");
        if shows_devices {
            write!(
                message,
                ", device {}",
                DeviceLabel::new(spec.device, &devices)
            )
            .expect("writing to a String is infallible");
        }
    }

    TensorError::new(error.kind(), message)
}

fn capture_operation<O: Operation>(
    operation: O,
    tensors: &[&Tensor],
    runtime: &Runtime,
) -> Result<O::Output, TensorError>
where
    O::Output: FromTensors,
{
    mixed_runtime(runtime, tensors)?;

    if promotes::<O>(tensors) {
        return super::promote::promote_then_apply(operation, tensors);
    }

    let catalog = runtime.catalog();
    let descriptor = catalog
        .operation_for::<O>()
        .ok_or_else(|| TensorError::new(ErrorKind::Catalog, "operation is not registered"))?;

    let specs = tensor_specs(tensors);

    check_registered_inputs(catalog, descriptor, specs.as_ref())?;

    let recording = recording_admitted(descriptor, tensors)?;

    // Every admission check above ran without evaluating an input; discovery may evaluate.
    let operation = operation.discover(tensors)?;
    // The inferred specs stay where inference returned them; `?` would move them.
    let mut inferred = O::infer(operation.attributes(), specs.as_ref());
    let inferred = match &mut inferred {
        Ok(inferred) => inferred,
        Err(error) => return Err(error.clone()),
    };

    if inferred.len() != descriptor.aliases().len() {
        return Err(TensorError::new(
            ErrorKind::Catalog,
            "inferred output arity does not match registration",
        ));
    }

    let numerics = catalog.numerics();
    let contract = (specs.as_ref(), descriptor.aliases());

    // Validate the author's output conversion before any externally visible effect.
    // One output is the common arity: its layout is copied once, into the heap value.
    let (execution, attributes, mut output_tensors) = if let InferredOutputs::One(spec) = &*inferred
    {
        let (dtype, device) = resolve_output(catalog, spec, (contract.0, contract.1[0]))?;
        let attributes = InvocationAttributes::capture(operation.attributes());
        let inputs = Consist::gather(tensors.iter().map(|tensor| Rc::clone(tensor.value())));
        let invocation = (descriptor.id(), attributes.clone(), numerics);
        let (execution, value) =
            Value::deferred_single((runtime, inputs), (dtype, &spec.layout, device), invocation);

        (
            execution,
            attributes,
            Consist::One([Tensor::from_value(value)]),
        )
    } else {
        let inferred = mem::replace(inferred, InferredOutputs::empty());
        let outputs = resolve_outputs(catalog, inferred, contract)?;
        let attributes = InvocationAttributes::capture(operation.attributes());
        let inputs = Consist::gather(tensors.iter().map(|tensor| Rc::clone(tensor.value())));
        let invocation = (descriptor.id(), attributes.clone(), numerics);
        let (execution, values) = Value::deferred_dispatch((runtime, inputs), outputs, invocation);

        (
            execution,
            attributes,
            values.into_iter().map(Tensor::from_value).collect(),
        )
    };

    if recording {
        execution.mark_tracked();
    }

    if let Some(differentiation) = descriptor.differentiation() {
        record_operation(
            (differentiation, attributes.into_saved()),
            tensors,
            output_tensors.as_mut(),
        );
    }

    let output = from_consist(output_tensors)?;
    execution.admit_forward(runtime);

    // A zero-output invocation has no Tensor that can trigger deferred work.
    if !descriptor.effects().is_pure()
        || descriptor.aliases().is_empty()
        || DeferralPolicy::for_runtime(runtime).is_immediate()
    {
        realize_invocation(&execution)?;
    }

    Ok(output)
}

fn mixed_runtime(runtime: &Runtime, tensors: &[&Tensor]) -> Result<(), TensorError> {
    if let Some(ordinal) = tensors
        .iter()
        .position(|tensor| !runtime.same_owner(tensor.value().runtime()))
    {
        return Err(TensorError::new(
            ErrorKind::Execution,
            format!(
                "input {ordinal} and the invocation use different runtimes; operands must share one runtime, so create them inside the same `runtime.enter(|| ...)` call"
            ),
        ));
    }
    Ok(())
}

/// Whether a binary call with mixed operand dtypes leaves for the promoting path.
/// One 16-byte id compare on the same-dtype path.
#[inline(always)]
fn promotes<O: Operation>(tensors: &[&Tensor]) -> bool {
    O::PROMOTION != Promotion::Exact
        && tensors.len() == 2
        && tensors[0].value().dtype() != tensors[1].value().dtype()
        // Pow binds original buffers and converts each bounded load tile in its kernel.
        && TypeId::of::<O>() != TypeId::of::<crate::ops::Pow>()
}

/// Borrowed specs of the operands. The common arities build each spec in its slot of
/// the list.
#[inline(always)]
fn tensor_specs<'a>(tensors: &[&'a Tensor]) -> Consist<TensorSpec<&'a Layout>> {
    match tensors {
        [only] => Consist::One([tensor_spec(only)]),
        [left, right] => Consist::Two([tensor_spec(left), tensor_spec(right)]),
        _ => Consist::gather(tensors.iter().map(|tensor| tensor_spec(tensor))),
    }
}

#[inline(always)]
fn tensor_spec(tensor: &Tensor) -> TensorSpec<&Layout> {
    TensorSpec::new(
        tensor.dtype().identity(),
        tensor.layout(),
        tensor.device().identity(),
    )
}

/// Whether this call records for gradients. A tracked call needs a derivative
/// declaration that covers every input.
#[inline(always)]
fn recording_admitted(
    descriptor: &OperationDescriptor,
    tensors: &[&Tensor],
) -> Result<bool, TensorError> {
    let recording = is_highball() && tensors.iter().any(|tensor| tensor.track().is_some());
    if recording && descriptor.differentiation().is_none() {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "tracked operation has no derivative declaration",
        ));
    }
    if recording
        && descriptor
            .differentiation()
            .is_some_and(|rule| rule.edges.len() < tensors.len())
    {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "derivative declaration does not cover this input arity",
        ));
    }

    Ok(recording)
}

pub(crate) fn check_registered_inputs(
    catalog: &Catalog,
    descriptor: &OperationDescriptor,
    specs: &[TensorSpec<&Layout>],
) -> Result<(), TensorError> {
    if !descriptor.input_arity().permits(specs.len()) {
        return Err(TensorError::new(
            ErrorKind::Catalog,
            "input arity does not match the registered operation",
        ));
    }

    let domain = descriptor.domain();
    for spec in specs {
        if !domain.dtypes.permits(spec.dtype) {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "input dtype is outside the operation domain",
            ));
        }
        if !domain.devices.permits(spec.device) {
            return Err(catalog.operation_device_error(
                descriptor.identity(),
                (
                    specs,
                    TensorError::new(
                        ErrorKind::Device,
                        "input device is outside the operation domain",
                    ),
                ),
            ));
        }
        if !domain.ranks.permits(spec.rank()) {
            let expected = match domain.ranks {
                RankConstraint::Any => "any rank".to_owned(),
                RankConstraint::AtLeast(minimum) => format!("at least {minimum}D"),
                RankConstraint::Inclusive { min, max } => format!("rank in [{min}, {max}]"),
            };

            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "{}(): input shape {:?} has rank {}; expected {expected}; input rank is outside the operation domain",
                    descriptor.identity().name,
                    spec.shape(),
                    spec.rank()
                ),
            ));
        }
    }

    Ok(())
}

pub(crate) fn resolve_outputs(
    catalog: &Catalog,
    inferred: InferredOutputs,
    contract: (&[TensorSpec<&Layout>], &[OutputAlias]),
) -> Result<Consist<DeferredOutput>, TensorError> {
    inferred
        .into_consist()
        .into_iter()
        .zip(contract.1)
        .map(|(spec, alias)| {
            let (dtype, device) = resolve_output(catalog, &spec, (contract.0, *alias))?;

            Ok(DeferredOutput {
                dtype,
                layout: spec.layout,
                device,
            })
        })
        .collect()
}

/// Installed dtype and device of one inferred output, after its layout and alias checks.
fn resolve_output(
    catalog: &Catalog,
    spec: &TensorSpec,
    (inputs, alias): (&[TensorSpec<&Layout>], OutputAlias),
) -> Result<(CatalogDtypeId, DeviceInstance), TensorError> {
    let dtype = catalog
        .lookup_dtype(spec.dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "inferred dtype is not installed"))?;
    let installed = catalog.dtype(dtype).expect("validated dtype id");

    if spec.layout.element_stride() != installed.element_stride() {
        return Err(TensorError::new(
            ErrorKind::Layout,
            "inferred layout stride does not match dtype",
        ));
    }

    let device = catalog
        .lookup_device(spec.device)
        .copied()
        .ok_or_else(|| TensorError::new(ErrorKind::Device, "inferred device is not installed"))?;

    match alias {
        OutputAlias::Fresh => {
            if !spec.layout.is_contiguous()
                || (!spec.layout.is_empty()
                    && spec.layout.byte_offset() % installed.alignment() != 0)
            {
                return Err(TensorError::new(
                    ErrorKind::Layout,
                    "fresh kernel outputs require an aligned contiguous layout",
                ));
            }
        }
        OutputAlias::ViewOf { input } => {
            let source = inputs.get(input as usize).ok_or_else(|| {
                TensorError::new(ErrorKind::Catalog, "alias input is out of range")
            })?;

            // Bounds alone cannot prove initialized scalar starts. General
            // transforms use the checked Tensor view methods, not raw claims.
            if spec.dtype != source.dtype
                || spec.device != source.device
                || &spec.layout != source.layout
            {
                return Err(TensorError::new(
                    ErrorKind::Layout,
                    "extension alias must preserve the input mapping and representation",
                ));
            }
        }
    }

    Ok((dtype, device))
}

#[inline]
fn from_consist<O: FromTensors>(tensors: Consist<Tensor>) -> Result<O, TensorError> {
    match tensors {
        Consist::Empty => O::from_no_tensors(),
        Consist::One([tensor]) => O::from_one_tensor(tensor),
        Consist::Two([left, right]) => O::from_two_tensors(left, right),
        Consist::Three(tensors) => O::from_three_tensors(tensors),
        Consist::Four(tensors) => O::from_four_tensors(tensors),
        Consist::DoubleOver(tensors) => O::from_tensors(tensors),
    }
}

#[cfg(test)]
mod tests;
