//! Bounded ready-input capture for structured source patterns.
use std::rc::Rc;
use std::sync::Arc;

use crate::Runtime;
use crate::consist::Consist;
use crate::execution::Value;
use crate::operation::{CatalogOpId, InvocationAttributes, Numerics};
use crate::ops::{Add, LogSoftmax, Matmul, Mul, Relu, Softmax, Sum, softmax::producer::Kind};
use crate::plan::reduction::compile_structured;
use crate::runtime::Catalog;

/// Source elements below which discovery declines: capture costs more than the fusion saves.
pub(super) const CAPTURE_FLOOR_ELEMENTS: usize = 1024;

/// Declared structured source patterns a root operation can name.
#[derive(Clone, Copy)]
struct Pattern {
    product: bool,
    epilogue: bool,
    row_kind: Option<Kind>,
}

/// Ready operands of the previous stage with the facts that shape the fused recipe.
struct Captured {
    operands: Consist<Rc<Value>>,
    bias_first: bool,
    matmul: Option<Matmul>,
    dim: Option<i64>,
}

/// Discover only declared structured patterns, before cloning source metadata.
pub(super) fn discover_structured(
    root: &Rc<Value>,
) -> Option<(Arc<super::Executable>, Consist<Rc<Value>>)> {
    let runtime = root.runtime();
    let execution = root.execution()?;

    // A Sum or Relu below the capture floor leaves before any recipe or handle is touched.
    if execution
        .sole_input_numel()
        .is_none_or(|numel| numel < CAPTURE_FLOOR_ELEMENTS)
    {
        return None;
    }

    if execution.is_tracked() || !root.fusion_pending() {
        return None;
    }

    let operation = execution.dispatched_operation()?;
    let catalog = runtime.catalog();

    // Every other operation leaves on a name compare before any type lookup.
    if !matches!(
        catalog.operation(operation)?.identity().name,
        "sum" | "relu" | "softmax" | "log_softmax"
    ) {
        return None;
    }

    let pattern = classify_operation(catalog, operation);

    if !pattern.product && !pattern.epilogue && pattern.row_kind.is_none() {
        return None;
    }

    let (_, attributes, numerics, terminal) = execution.fusion_snapshot()?;
    let captured = previous_stage(catalog, pattern, (attributes, numerics, terminal))?;

    // Ready external operands preserve the ordinary dependency/failure order and
    // prevent a nested source from being silently reordered through this region.
    if captured
        .operands
        .as_ref()
        .iter()
        .any(|value| !value.is_ready())
    {
        return None;
    }

    runtime
        .plan_fusion(|| build_recipe(runtime, pattern, captured))
        .flatten()
}

/// Name which declared pattern, if any, the dispatched operation belongs to.
#[inline]
fn classify_operation(catalog: &Catalog, operation: CatalogOpId) -> Pattern {
    let product = catalog
        .operation_for::<Sum>()
        .is_some_and(|known| known.id() == operation);
    let epilogue = catalog
        .operation_for::<Relu>()
        .is_some_and(|known| known.id() == operation);

    let row_kind = if catalog
        .operation_for::<Softmax>()
        .is_some_and(|known| known.id() == operation)
    {
        Some(Kind::Softmax)
    } else if catalog
        .operation_for::<LogSoftmax>()
        .is_some_and(|known| known.id() == operation)
    {
        Some(Kind::LogSoftmax)
    } else {
        None
    };

    Pattern {
        product,
        epilogue,
        row_kind,
    }
}

/// Check the terminal stage against the pattern and collect the operands it consumes.
#[inline]
fn previous_stage(
    catalog: &Catalog,
    pattern: Pattern,
    snapshot: (InvocationAttributes, Numerics, Consist<Rc<Value>>),
) -> Option<Captured> {
    let (attributes, numerics, terminal) = snapshot;

    let dim = if pattern.row_kind.is_some() {
        Some(*attributes.as_any().downcast_ref::<i64>()?)
    } else {
        None
    };

    if !numerics.is_strict() || terminal.as_ref().len() != 1 {
        return None;
    }

    let previous = &terminal.as_ref()[0];

    if !previous.fusion_private() || previous.layout().numel() < CAPTURE_FLOOR_ELEMENTS {
        return None;
    }

    let previous_execution = previous.execution()?;
    let (previous_operation, _, _, previous_inputs) = previous_execution.fusion_snapshot()?;

    if previous_execution.is_tracked() {
        return None;
    }

    let (operands, bias_first, matmul) = if pattern.product {
        if catalog.operation_for::<Mul>()?.id() != previous_operation {
            return None;
        }

        (previous_inputs, false, None)
    } else if pattern.row_kind.is_some() {
        if catalog.operation_for::<Add>()?.id() != previous_operation
            || previous_inputs.as_ref().len() != 2
        {
            return None;
        }

        (previous_inputs, false, None)
    } else {
        if catalog.operation_for::<Add>()?.id() != previous_operation
            || previous_inputs.as_ref().len() != 2
        {
            return None;
        }

        let mut found = None;
        for (position, value) in previous_inputs.as_ref().iter().enumerate() {
            if !value.fusion_private() || !value.fusion_pending() {
                continue;
            }

            let candidate = value.execution()?;
            let (id, attributes, _, inputs) = candidate.fusion_snapshot()?;

            if id == catalog.operation_for::<Matmul>()?.id() && !candidate.is_tracked() {
                let attribute = *attributes.as_any().downcast_ref::<Matmul>()?;
                found = Some((position, inputs, attribute));
                break;
            }
        }

        let (position, inputs, attribute) = found?;
        let mut operands = inputs.into_iter().collect::<Vec<_>>();
        operands.push(Rc::clone(&previous_inputs.as_ref()[1 - position]));

        (
            operands.into_iter().collect(),
            position == 1,
            Some(attribute),
        )
    };

    Some(Captured {
        operands,
        bias_first,
        matmul,
        dim,
    })
}

/// Look the fused recipe up in the plan cache, or build, compile and insert it.
#[inline]
fn build_recipe(
    runtime: &Runtime,
    pattern: Pattern,
    captured: Captured,
) -> Option<(Arc<super::Executable>, Consist<Rc<Value>>)> {
    let Pattern {
        product,
        epilogue,
        row_kind,
    } = pattern;
    let Captured {
        operands,
        bias_first,
        matmul,
        dim,
    } = captured;

    let catalog = runtime.catalog();
    let specs = operands
        .as_ref()
        .iter()
        .map(|value| {
            crate::operation::TensorSpec::new(
                catalog.dtype(value.dtype()).expect("dtype").identity(),
                value.layout().clone(),
                value.device().identity(),
            )
        })
        .collect::<Vec<_>>();

    let encode = |identity: &mut super::Identity<'_>| {
        identity.word(3);
        identity.word(match row_kind {
            Some(Kind::Softmax) => 2,
            Some(Kind::LogSoftmax) => 3,
            None => usize::from(epilogue),
        });
        identity.word(usize::from(bias_first));
        identity.word(matmul.map_or(0, Matmul::bits) as usize);
        if let Some(dim) = dim {
            identity.word(dim as usize);
        }
        for spec in &specs {
            identity.spec(spec.as_borrowed());
        }
    };

    if let Some(artifact) = runtime.cached_plan(&encode) {
        return Some((artifact, operands));
    }

    let mut builder = super::Fusion::builder(runtime);
    let slots = specs
        .iter()
        .cloned()
        .map(|spec| builder.input(spec))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;

    let output = if product {
        let product = builder.operation(Mul, &slots).ok()?[0];
        builder.operation(Sum, &[product]).ok()?[0]
    } else if let Some(kind) = row_kind {
        let add = builder.operation(Add, &slots).ok()?[0];
        match kind {
            Kind::Softmax => builder
                .operation(Softmax::new(dim? as isize), &[add])
                .ok()?[0],
            Kind::LogSoftmax => builder
                .operation(LogSoftmax::new(dim? as isize), &[add])
                .ok()?[0],
        }
    } else {
        let mm = builder.operation(matmul?, &slots[..2]).ok()?[0];
        let add = builder
            .operation(
                Add,
                &if bias_first {
                    [slots[2], mm]
                } else {
                    [mm, slots[2]]
                },
            )
            .ok()?[0];
        builder.operation(Relu, &[add]).ok()?[0]
    };

    let source = builder.finish(&[output]).ok()?;

    let specs = operands
        .as_ref()
        .iter()
        .map(|value| {
            crate::operation::TensorSpec::new(
                catalog.dtype(value.dtype()).expect("dtype").identity(),
                value.layout().clone(),
                value.device().identity(),
            )
        })
        .collect();

    let binding = super::region::bind_nodes(&source, specs).ok()?;
    let plan = compile_structured(runtime, binding.region(&source)).ok()??;
    let artifact = plan.into_executable(runtime).ok()?;

    runtime.cache_plan(&encode, &artifact);

    Some((artifact, operands))
}
