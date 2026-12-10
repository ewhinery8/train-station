//! Immutable interpreted schedules and bounded linear-region discovery.
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::execution::Value;
use crate::kernel::{ConfigurationQuery, KernelConfiguration, KernelSignature, select_kernel};
use crate::operation::InvocationAttributes;
use crate::plan::Fusion;
use crate::plan::clamped_worker_limit;
use crate::plan::region::Binding;
use crate::{CatalogOpId, Executable, Numerics, OutputAlias, TensorSpec};

/// Most nodes in one fused unary/binary chain.
const MAX_TILE_CHAIN: usize = 64;
/// L1 data cache bytes assumed when the hardware reports none.
const DEFAULT_L1_BYTES: u64 = 32 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum TileInput {
    External(usize),
    Previous,
}

#[derive(Clone)]
pub(crate) struct TileNode {
    pub(crate) operation: CatalogOpId,
    pub(crate) attributes: InvocationAttributes,
    pub(crate) inputs: Box<[TileInput]>,
    pub(crate) kernel: usize,
    pub(crate) configuration: KernelConfiguration,
    pub(crate) paired: bool,
}

pub(crate) struct TiledSchedule {
    pub(crate) nodes: Box<[TileNode]>,
    pub(crate) configurations: Box<[KernelConfiguration]>,
    pub(crate) scratch_slots: usize,
    /// Per-rank tile buffers for inputs that are not packed at execution. Zero for
    /// automatic plans, whose externals are packed by admission.
    pub(crate) gather_slots: usize,
    /// Compiled plans classify externals at execution; their shape is not frozen.
    pub(crate) guarded: bool,
    /// Frozen traversal when every input layout is fixed (exact compilation).
    pub(crate) walk: Option<super::iteration::Walk>,
}

impl std::fmt::Debug for TiledSchedule {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TiledSchedule")
            .field("configurations", &self.configurations)
            .field("scratch_slots", &self.scratch_slots)
            .field("gather_slots", &self.gather_slots)
            .field("guarded", &self.guarded)
            .finish_non_exhaustive()
    }
}

struct Pending {
    value: Rc<Value>,
    operation: CatalogOpId,
    attributes: InvocationAttributes,
    inputs: Consist<Rc<Value>>,
    previous: Option<usize>,
    key: crate::OperationKey,
}

fn spec(value: &Value) -> TensorSpec<&crate::Layout> {
    TensorSpec::new(
        value
            .runtime()
            .dtype(value.dtype())
            .expect("installed dtype")
            .identity(),
        value.layout(),
        value.device().identity(),
    )
}

fn owned(value: &Value) -> TensorSpec {
    let spec = spec(value);
    TensorSpec::new(spec.dtype, spec.layout.clone(), spec.device)
}

pub(super) fn discover_tiled(root: &Rc<Value>) -> Option<(Arc<Executable>, Consist<Rc<Value>>)> {
    let runtime = root.runtime();
    let epoch = runtime.cpu_hardware().epoch();
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());

    let unchanged = || {
        runtime.cpu_hardware().epoch() == epoch
            && runtime
                .cpu_executor()
                .client_worker_limit(runtime.cpu_client())
                == worker_limit
    };

    let (pending, mut external) = discover_chain(root)?;
    external.reverse();
    let (indices, inputs) = chain_inputs(external);
    let inputs = Consist::from_vec(inputs);

    // Scoped tile hooks establish host addressability, but distinct device
    // contexts are still separate allocation domains. Keep their ordinary
    // kernels unless every temporary and external input matches this CPU domain.
    let device = runtime.cpu_device()?.identity();

    if pending
        .iter()
        .any(|node| node.value.device().identity() != device)
        || inputs
            .as_ref()
            .iter()
            .any(|input| input.device().identity() != device)
    {
        return None;
    }

    let encode = |identity: &mut super::Identity<'_>| {
        identity.word(1);
        identity.word(runtime.numerics().bits() as usize);
        identity.word(inputs.as_ref().len());

        for input in inputs.as_ref() {
            identity.spec(spec(input));
        }

        identity.word(pending.len());
        for node in pending.iter().rev() {
            identity.word(node.operation.index() as usize);
            identity.field(node.key.as_bytes());
            identity.spec(spec(&node.value));
            identity.word(node.inputs.as_ref().len());
            for (ordinal, input) in node.inputs.as_ref().iter().enumerate() {
                if Some(ordinal) == node.previous {
                    identity.word(0);
                } else {
                    identity.word(1);
                    identity.word(indices[&Rc::as_ptr(input)]);
                }
            }
        }
    };

    if let Some(artifact) = runtime.cached_plan(&encode) {
        return (valid(&pending) && unchanged()).then_some((artifact, inputs));
    }

    let mut nodes = select_nodes(&pending, &indices)?;
    pair_nodes(runtime, &mut nodes);

    // At most one external edge per internal node plus two leaf inputs:
    // the 64-node unary/binary chain admits at most 65 external Values. Admission
    // bounds every input/output rank before these first owned Layout clones.
    let inputs_specs: Vec<_> = inputs.as_ref().iter().map(|value| owned(value)).collect();
    let source = super::capture::source(runtime, &inputs_specs, &nodes).ok()?;
    let binding = super::region::bind_nodes(&source, inputs_specs.clone()).ok()?;

    if let Some(mut plan) = source.make_up(runtime, binding.region(&source)).ok()? {
        if !valid(&pending) || !unchanged() {
            return None;
        }

        plan.source = Some(Arc::new(source));
        let artifact = plan.into_executable(runtime).ok()?;
        runtime.cache_plan(&encode, &artifact);
        return Some((artifact, inputs));
    }

    let bound = BoundChain {
        input_specs: inputs_specs,
        source,
        binding,
    };
    let artifact = schedule_tiled(root, nodes, bound)?;

    if !valid(&pending) || !unchanged() {
        return None;
    }

    let artifact = Arc::new(artifact);
    runtime.cache_plan(&encode, &artifact);
    Some((artifact, inputs))
}

/// Deduplicates the chain's external values by identity, in first-use order.
fn chain_inputs(external: Vec<Rc<Value>>) -> (HashMap<*const Value, usize>, Vec<Rc<Value>>) {
    let mut indices = HashMap::new();
    let mut inputs = Vec::new();

    for value in external {
        let next = indices.len();
        if let std::collections::hash_map::Entry::Vacant(entry) = indices.entry(Rc::as_ptr(&value))
        {
            entry.insert(next);
            inputs.push(value);
        }
    }

    (indices, inputs)
}

/// Selects a kernel for each pending node, oldest first, or declines the chain.
fn select_nodes(
    pending: &[Pending],
    indices: &HashMap<*const Value, usize>,
) -> Option<Vec<TileNode>> {
    let mut nodes = Vec::with_capacity(pending.len());

    for node in pending.iter().rev() {
        let (kernel, configuration) = select_pending(node)?;

        nodes.push(TileNode {
            operation: node.operation,
            attributes: node.attributes.clone(),
            inputs: node
                .inputs
                .as_ref()
                .iter()
                .enumerate()
                .map(|(ordinal, value)| {
                    if Some(ordinal) == node.previous {
                        TileInput::Previous
                    } else {
                        TileInput::External(indices[&Rc::as_ptr(value)])
                    }
                })
                .collect(),
            kernel,
            configuration,
            paired: false,
        });
    }

    Some(nodes)
}

/// A chain the region compiler declined: its external specs, source and binding.
struct BoundChain {
    input_specs: Vec<TensorSpec>,
    source: Fusion,
    binding: Binding,
}

/// Builds the tiled schedule for a chain whose region the compiler declined.
fn schedule_tiled(root: &Rc<Value>, nodes: Vec<TileNode>, bound: BoundChain) -> Option<Executable> {
    let runtime = root.runtime();
    let BoundChain {
        input_specs: inputs_specs,
        source,
        binding,
    } = bound;

    let artifact = runtime.capture_executable(root.execution()?, false).ok()?;
    let mut artifact = Arc::try_unwrap(artifact).ok()?;

    let l1_budget = runtime
        .cpu_hardware()
        .cache_groups()
        .iter()
        .filter(|group| group.level() == 1)
        .filter_map(|group| group.size_bytes())
        .min()
        .unwrap_or(DEFAULT_L1_BYTES);

    let (configurations, scratch_slots) = super::tile_schedule::configure(
        &mut artifact.plan,
        &nodes,
        super::tile_schedule::ScheduleFacts {
            numel: root.layout().numel(),
            external_inputs: inputs_specs.len(),
            l1_budget,
            gather_slots: 0,
            workers: u32::MAX,
            ladder: runtime.tuning_ladder(),
        },
    )?;

    artifact.plan.inputs = inputs_specs.into_boxed_slice();
    artifact.plan.failure = binding.region(&source).failure();
    artifact.plan.source = Some(Arc::new(source));

    artifact.plan.scratch = configurations
        .iter()
        .map(|configuration| super::scratch::ScratchPlan::tiled(*configuration, scratch_slots))
        .collect::<Option<Vec<_>>>()?
        .into_boxed_slice();

    artifact.plan.tiled = Some(Box::new(TiledSchedule {
        nodes: nodes.into_boxed_slice(),
        configurations,
        scratch_slots,
        gather_slots: 0,
        guarded: false,
        walk: None,
    }));

    Some(artifact)
}

/// Pairs adjacent single-input nodes of one kernel that the kernel can compose.
pub(super) fn pair_nodes(runtime: &crate::Runtime, nodes: &mut [TileNode]) {
    let mut ordinal = 0;
    while ordinal + 1 < nodes.len() {
        let (node, next) = (&nodes[ordinal], &nodes[ordinal + 1]);
        if node.inputs.len() == 1
            && next.inputs.as_ref() == [TileInput::Previous]
            && node.kernel == next.kernel
            && runtime.catalog().kernels()[node.kernel]
                .supports_pair(node.attributes.as_any(), next.attributes.as_any())
        {
            nodes[ordinal].paired = true;
            ordinal += 2;
        } else {
            ordinal += 1;
        }
    }
}

fn discover_chain(root: &Rc<Value>) -> Option<(Vec<Pending>, Vec<Rc<Value>>)> {
    let mut pending = Vec::new();
    let mut external = Vec::new();
    let mut value = Rc::clone(root);

    // Every successful iteration consumes one unique single-use edge. The fixed
    // bound makes repeated discovery on rejected long graphs O(V+E), not O(V²).
    for _ in 0..MAX_TILE_CHAIN {
        let Some(node) = admit(&value) else {
            break;
        };

        let inputs = node.inputs.as_ref();
        let mut child = None;
        for (ordinal, input) in inputs.iter().enumerate() {
            if input.fusion_private()
                && !input.is_ready()
                && admit(input).is_some()
                && child.replace(ordinal).is_some()
            {
                return None;
            }
        }

        if child.is_some_and(|ordinal| inputs[..ordinal].iter().any(|input| !input.is_ready())) {
            // The ordinary right-to-left dependency walk would execute an
            // internal producer before this external dependency. Keep that order.
            return None;
        }

        for (ordinal, input) in inputs.iter().enumerate().rev() {
            if Some(ordinal) != child {
                external.push(Rc::clone(input));
            }
        }

        let next = child.map(|ordinal| Rc::clone(&inputs[ordinal]));
        pending.push(Pending {
            previous: child,
            ..node
        });

        let Some(next) = next else {
            break;
        };
        value = next;
    }

    if pending.len() < 2 {
        return None;
    }

    if pending.len() == MAX_TILE_CHAIN && pending.last().is_some_and(|node| node.previous.is_some())
    {
        // Last candidate's producer becomes an external boundary at the cap.
        let last = pending.last_mut().expect("nonempty region");
        external.push(Rc::clone(
            &last.inputs.as_ref()[last.previous.take().expect("child")],
        ));
    }

    Some((pending, external))
}

fn admit(value: &Rc<Value>) -> Option<Pending> {
    if value.layout().rank() > super::FusionLimits::DEFAULT.rank || !value.fusion_pending() {
        return None;
    }

    let runtime = value.runtime();
    let execution = value.execution()?;
    let (operation, attributes, numerics, inputs) = execution.fusion_snapshot()?;

    if numerics != Numerics::STRICT
        || inputs
            .as_ref()
            .iter()
            .any(|input| input.layout().rank() > super::FusionLimits::DEFAULT.rank)
    {
        return None;
    }

    let descriptor = runtime.catalog().operation(operation)?;

    if !descriptor.effects().is_pure() || descriptor.aliases() != [OutputAlias::Fresh] {
        return None;
    }

    let key = descriptor.key(attributes.as_any()).ok()??;

    if key.as_bytes().len() > super::FusionLimits::DEFAULT.attribute_bytes {
        return None;
    }

    let input_specs: Consist<_> = inputs.as_ref().iter().map(|input| spec(input)).collect();
    let output_specs = [spec(value)];
    let signature = KernelSignature {
        inputs: input_specs.as_ref(),
        outputs: &output_specs,
        numerics,
    };

    let offered = if descriptor.has_nonreal_candidates()
        && input_specs
            .as_ref()
            .first()
            .is_some_and(|input| runtime.catalog().is_real_float(input.dtype))
    {
        descriptor.without_nonreal_candidates()
    } else {
        descriptor.all_candidates()
    };

    if !offered.iter().any(|&index| {
        let kernel = &runtime.catalog().kernels()[index as usize];
        kernel.features_enabled(runtime.catalog().disabled_kernel_features())
            && numerics.contains(kernel.required_numerics())
            && kernel.supports(attributes.as_any(), signature)
            && kernel.supports_tile(attributes.as_any(), signature)
    }) {
        return None;
    }

    Some(Pending {
        value: Rc::clone(value),
        operation,
        attributes,
        inputs,
        previous: None,
        key,
    })
}

fn select_pending(node: &Pending) -> Option<(usize, KernelConfiguration)> {
    let runtime = node.value.runtime();
    let input_specs: Consist<_> = node
        .inputs
        .as_ref()
        .iter()
        .map(|input| spec(input))
        .collect();
    let output_specs = [spec(&node.value)];
    let signature = KernelSignature {
        inputs: input_specs.as_ref(),
        outputs: &output_specs,
        numerics: runtime.numerics(),
    };

    let hardware = runtime.cpu_hardware();
    let query = ConfigurationQuery::new(signature, Some(&hardware), clamped_worker_limit(runtime));
    let selected = select_kernel(
        runtime.catalog(),
        (node.operation, node.attributes.as_any()),
        query,
    )
    .ok()?;

    if !selected
        .kernel
        .supports_tile(node.attributes.as_any(), signature)
    {
        return None;
    }

    let kernel = runtime
        .catalog()
        .kernels()
        .iter()
        .position(|kernel| std::ptr::eq(kernel, selected.kernel))?;

    Some((kernel, selected.configuration))
}

fn valid(nodes: &[Pending]) -> bool {
    nodes.iter().enumerate().all(|(ordinal, node)| {
        node.value.fusion_pending() && (ordinal == 0 || node.value.fusion_private())
    })
}
