//! Demand-bound compiled training over registered ordinary operation VJPs.
mod backward;

pub(super) use backward::record;

use std::sync::Arc;

use crate::gradtrack::{DifferentiationVTable, RequestedInputs, SaveKind, SavedOrigin};
use crate::operation::TensorSpec;
use crate::ops::{Add, Mul, Sum};
use crate::plan::{
    Executable, Fusion,
    compile::build::{Requests, build},
    compile::select::select,
    compile::variants::finish,
    region::{RegionSave, bind_nodes},
};
use crate::{F32_DTYPE, Runtime, Tensor, TensorError};

/// One derivative callback and its original input/output slot maps.
pub(super) struct Step {
    pub(super) node: usize,
    pub(super) demand: Box<[usize]>,
    pub(super) saves: Box<[(SavedOrigin, usize, SaveKind)]>,
    pub(super) rule: &'static DifferentiationVTable,
}

/// Immutable derivative schedule. All element snapshots belong to an invocation.
pub(super) struct Training {
    pub(super) demand: Box<[usize]>,
    pub(super) specs: Box<[TensorSpec]>,
    pub(super) steps: Box<[Step]>,
    pub(super) saves: Box<[RegionSave]>,
    pub(super) root: usize,
}

impl std::fmt::Debug for Training {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Training")
            .field("demand", &self.demand)
            .field("steps", &self.steps.len())
            .finish()
    }
}

impl Training {
    pub(super) fn bytes(&self) -> usize {
        let mut bytes = super::cache::rounded(size_of::<Self>())
            + super::cache::rounded(size_of_val(self.demand.as_ref()))
            + super::cache::specs_bytes(&self.specs)
            + super::cache::rounded(size_of_val(self.steps.as_ref()))
            + super::cache::rounded(size_of_val(self.saves.as_ref()));

        for step in &self.steps {
            bytes += super::cache::rounded(size_of_val(step.demand.as_ref()))
                + super::cache::rounded(size_of_val(step.saves.as_ref()));
        }

        bytes
    }
}

pub(super) fn prepare(
    root: &Arc<Executable>,
    owner: &Runtime,
    inputs: &[&Tensor],
) -> Result<Option<Arc<Executable>>, TensorError> {
    let set = root.plan.compiled().expect("compiled root");
    let source = &set.definition;

    if source.training.is_some()
        || source.outputs.len() != 1
        || source.nodes.len() > 32
        || source.inputs.len() > 32
        || source.identity.is_none()
        || inputs
            .iter()
            .any(|input| input.dtype().identity() != F32_DTYPE.identity())
    {
        return Ok(None);
    }

    if select(set, owner, inputs).is_err() {
        // A forward guard miss cannot hide a demanded missing derivative from explain.
        demands(source, inputs)?;
        return Ok(None);
    }

    let encode = |identity: &mut super::Identity<'_>| {
        identity.word(6);
        identity.field(source.identity().expect("checked key").key().as_bytes());
        identity.word(owner.numerics().bits() as usize);
        identity.word(source.limits().rewrites);
        identity.word(source.limits().candidates);
        let limits = set.limits;
        for limit in [
            limits.variants,
            limits.bytes,
            limits.expressions,
            limits.candidates,
            limits.declined,
            limits.min_elements,
        ] {
            identity.word(limit);
        }

        for input in inputs {
            identity.spec(TensorSpec::new(
                input.dtype().identity(),
                input.layout(),
                input.device().identity(),
            ));
            identity.word(usize::from(input.track().is_some()));
        }
    };

    let cached = owner.cached_plan(&encode);
    if cached.is_some() {
        return Ok(cached);
    }

    let artifact = bind(owner, (source, set.limits), inputs)?;
    if let Some(artifact) = &artifact {
        owner.cache_plan(&encode, artifact);
    }

    Ok(artifact)
}

fn bind(
    owner: &Runtime,
    (source, limits): (&Fusion, super::CompileLimits),
    inputs: &[&Tensor],
) -> Result<Option<Arc<Executable>>, TensorError> {
    let Some(training) = schedule(source, inputs)? else {
        return Ok(None);
    };

    let specs = training.specs[..inputs.len()].to_vec();
    let mut definition = source.clone();
    definition.training = Some(Arc::new(training));

    // Runtime extents bind an exact, separately bounded entry; no live input is retained.
    for (input, spec) in definition.inputs.iter_mut().zip(&specs) {
        input.spec = spec.clone();
        input.dimensions = None;
    }

    definition.identity = super::region::identity(&definition);
    let definition = Arc::new(definition);

    let requests = Requests {
        exact: vec![specs.into_boxed_slice()],
        shape: false,
    };
    let Ok(built) = build(owner, &definition, (&requests, limits)) else {
        return Ok(None);
    };

    if built.variants.is_empty() {
        return Ok(None);
    }

    finish(owner, &definition, (built, limits)).map(Some)
}

/// The finite subset admits metadata saves everywhere and tensor saves of inputs.
/// A required intermediate tensor save declines before forward runs.
fn schedule(source: &Fusion, inputs: &[&Tensor]) -> Result<Option<Training>, TensorError> {
    let Some(mut demands) = demands(source, inputs)? else {
        return Ok(None);
    };

    let root = source.outputs[0].index;

    if root < inputs.len() || demands[root - inputs.len()].is_empty() {
        return Ok(None);
    }

    // Checked Fusion slots are dense; demands admitted exactly one output per node.
    let mut needed = vec![false; inputs.len() + source.nodes.len()];
    needed[root] = true;
    let mut steps = Vec::new();
    let mut saves = Vec::new();
    for (index, node) in source.nodes.iter().enumerate().rev() {
        if !needed[node.outputs[0].index] {
            continue;
        }
        let demand = std::mem::take(&mut demands[index]);
        let rule = source
            .catalog
            .operation(node.descriptor)
            .expect("bound descriptor")
            .differentiation()
            .expect("checked derivative");
        let mut local = Vec::new();
        for (ordinal, slot) in node.inputs.iter().enumerate() {
            let origin = SavedOrigin::input(ordinal);
            let kind = rule.requested_save.map_or_else(
                || {
                    if rule.save.inputs.contains(ordinal) {
                        SaveKind::Tensor
                    } else if rule.edges.contains(ordinal) {
                        SaveKind::Layout
                    } else {
                        SaveKind::None
                    }
                },
                |save| {
                    save(
                        node.operation.attributes(),
                        RequestedInputs::from_ordinals(&demand),
                        origin,
                    )
                },
            );

            if kind == SaveKind::Tensor && slot.index >= inputs.len() {
                return Ok(None);
            }

            if kind != SaveKind::None {
                local.push((origin, slot.index, kind));
                if kind == SaveKind::Tensor
                    && !saves.iter().any(|save: &RegionSave| save.slot == *slot)
                {
                    saves.push(RegionSave { slot: *slot, kind });
                }
            }

            if demand.contains(&ordinal) {
                needed[slot.index] = true;
            }
        }

        steps.push(Step {
            node: index,
            demand,
            saves: local.into_boxed_slice(),
            rule,
        });
    }

    let Some(specs) = bound_specs(source, inputs)? else {
        return Ok(None);
    };

    let ordered = order(source, steps, root);
    saves.sort_by_key(|save| save.slot.index);

    Ok(Some(Training {
        demand: inputs
            .iter()
            .enumerate()
            .filter_map(|(ordinal, input)| {
                (input.track().is_some() && needed[ordinal]).then_some(ordinal)
            })
            .collect(),
        specs,
        steps: ordered.into_boxed_slice(),
        saves: saves.into_boxed_slice(),
        root,
    }))
}

/// Binds the source to the input specs and checks its derivatives; declines unless every spec is
/// F32 on the CPU.
#[inline]
fn bound_specs(
    source: &Fusion,
    inputs: &[&Tensor],
) -> Result<Option<Box<[TensorSpec]>>, TensorError> {
    let input_specs = inputs
        .iter()
        .map(|input| {
            TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            )
        })
        .collect();

    let binding = bind_nodes(source, input_specs)?;
    binding.check_derivatives(source, inputs)?;

    let region = binding.region(source);
    let specs = region.specs();

    if specs
        .iter()
        .any(|spec| spec.dtype != F32_DTYPE.identity() || spec.device != crate::runtime::CPU_DEVICE)
    {
        return Ok(None);
    }

    Ok(Some(specs.into()))
}

fn demands(source: &Fusion, inputs: &[&Tensor]) -> Result<Option<Vec<Box<[usize]>>>, TensorError> {
    let mut tracked: Vec<_> = inputs.iter().map(|input| input.track().is_some()).collect();
    let mut demands = Vec::new();
    for node in &source.nodes {
        let descriptor = source
            .catalog
            .operation(node.descriptor)
            .expect("bound descriptor");

        let known = source
            .catalog
            .operation_for::<Add>()
            .is_some_and(|op| op.id() == node.descriptor)
            || source
                .catalog
                .operation_for::<Mul>()
                .is_some_and(|op| op.id() == node.descriptor)
            || source
                .catalog
                .operation_for::<Sum>()
                .is_some_and(|op| op.id() == node.descriptor);

        if !known
            || node.outputs.len() != 1
            || !descriptor.effects().is_pure()
            || !descriptor.failure().is_content_total()
        {
            return Ok(None);
        }

        if !node.inputs.iter().any(|slot| tracked[slot.index]) {
            tracked.push(false);
            demands.push(Box::default());
            continue;
        }

        let Some(rule) = descriptor.differentiation() else {
            // Ordinary binding supplies the operation and concrete input diagnostics.
            return bound_specs(source, inputs).map(|_| None);
        };

        let demand: Box<[_]> = node
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(ordinal, slot)| {
                (tracked[slot.index] && rule.edges.contains(ordinal)).then_some(ordinal)
            })
            .collect();

        tracked.push(!demand.is_empty());
        demands.push(demand);
    }

    Ok(Some(demands))
}

fn order(source: &Fusion, mut steps: Vec<Step>, root: usize) -> Vec<Step> {
    // The ordinary ready-consumer order is fixed once for this topology/demand.
    let mut readers = vec![0usize; source.nodes.len()];
    for step in &steps {
        for &ordinal in &step.demand {
            let slot = source.nodes[step.node].inputs[ordinal].index;
            if slot >= source.inputs.len() {
                readers[slot - source.inputs.len()] += 1;
            }
        }
    }

    let mut ordered = Vec::with_capacity(steps.len());
    let mut ready = vec![root - source.inputs.len()];
    while let Some(index) = ready.pop() {
        let step = steps.remove(
            steps
                .iter()
                .position(|step| step.node == index)
                .expect("live derivative"),
        );

        for &ordinal in &step.demand {
            let slot = source.nodes[index].inputs[ordinal].index;
            if slot >= source.inputs.len() {
                let parent = slot - source.inputs.len();
                readers[parent] -= 1;
                if readers[parent] == 0 {
                    ready.push(parent);
                }
            }
        }

        ordered.push(step);
    }

    ordered
}

#[cfg(test)]
mod tests;
