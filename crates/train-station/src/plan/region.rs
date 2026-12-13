//! Borrowed canonical graph and checked concrete binding.
use crate::gradtrack::SaveKind;
use crate::operation::{
    CatalogOpId, EffectSet, FailureBehavior, Numerics, OperationIdentity, OperationKey,
    OutputAlias, Promotion, TensorSpec, check_registered_inputs, describe_input_error,
    resolve_outputs,
};
use crate::plan::definition::{DefinitionOperation, Fusion, Slot};
use crate::runtime::Catalog;
use crate::tensor::Layout;
use crate::{Runtime, TensorError};

/// One canonical source operation and its ordered value maps.
pub struct RegionNode {
    pub(super) descriptor: CatalogOpId,
    pub(super) identity: OperationIdentity,
    pub(super) inputs: Box<[Slot]>,
    pub(super) outputs: Box<[Slot]>,
    pub(super) operation: Box<dyn DefinitionOperation>,
    pub(super) key: Option<OperationKey>,
}

impl RegionNode {
    #[inline]
    /// Stable source-operation identity.
    pub const fn identity(&self) -> OperationIdentity {
        self.identity
    }

    #[inline]
    /// Operation index in the definition's frozen catalog.
    pub const fn operation_id(&self) -> CatalogOpId {
        self.descriptor
    }

    #[inline]
    /// Ordered operand slots, preserving repeated edges.
    pub fn inputs(&self) -> &[Slot] {
        &self.inputs
    }

    #[inline]
    /// Produced slots in the operation's output order.
    pub fn outputs(&self) -> &[Slot] {
        &self.outputs
    }

    #[inline]
    /// Canonical attribute key, or `None` for opaque operation semantics.
    pub const fn key(&self) -> Option<&OperationKey> {
        self.key.as_ref()
    }

    #[inline]
    /// Borrows the captured attributes when their concrete type is `A`.
    pub fn attributes<A: 'static>(&self) -> Option<&A> {
        self.operation.attributes().downcast_ref()
    }
}

impl Clone for RegionNode {
    fn clone(&self) -> Self {
        Self {
            descriptor: self.descriptor,
            identity: self.identity,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            operation: self.operation.duplicate(),
            key: self.key.clone(),
        }
    }
}

impl std::fmt::Debug for RegionNode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RegionNode")
            .field("identity", &self.identity)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

/// Conservative full-derivative requirement for one source value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RegionSave {
    /// Source value required by the derivative.
    pub slot: Slot,
    /// Metadata or tensor retention required for this value.
    pub kind: SaveKind,
}

/// Borrowed concrete source metadata, with no invocation data or Tensor handles.
///
/// # Stability
/// Preview: this planning extension surface and its [`RegionNode`] and [`RegionSave`]
/// metadata may change in a 0.x release.
#[derive(Clone, Copy, Debug)]
pub struct Region<'a> {
    pub(super) fusion: &'a Fusion,
    pub(super) binding: &'a Binding,
}

impl<'a> Region<'a> {
    #[inline]
    /// Construction and matching budgets of the source definition.
    pub const fn limits(self) -> super::FusionLimits {
        self.fusion.limits
    }

    #[inline]
    /// Canonical source nodes in definition order.
    pub fn nodes(self) -> &'a [RegionNode] {
        &self.fusion.nodes
    }

    #[inline]
    /// Concrete external operand specifications in declared order.
    pub fn inputs(self) -> &'a [TensorSpec] {
        &self.binding.specs[..self.fusion.inputs.len()]
    }

    /// Slot-indexed layouts are the exact public index maps, including signed strides.
    #[inline]
    pub fn specs(self) -> &'a [TensorSpec] {
        &self.binding.specs
    }

    #[inline]
    /// Slot-indexed input-edge and escaping-output use counts.
    pub fn uses(self) -> &'a [usize] {
        &self.binding.uses
    }

    #[inline]
    /// Escaping slots in the definition's public output order.
    pub fn outputs(self) -> &'a [Slot] {
        &self.fusion.outputs
    }

    #[inline]
    /// Derivative retention requirements for the bound source region.
    pub fn saves(self) -> &'a [RegionSave] {
        &self.binding.saves
    }

    #[inline]
    /// Escaping-output alias relationships to external inputs.
    pub fn aliases(self) -> &'a [OutputAlias] {
        &self.binding.aliases
    }

    #[inline]
    /// Numerical permissions of the source catalog.
    pub fn numerics(self) -> Numerics {
        self.fusion.catalog.numerics()
    }

    #[inline]
    /// Combined observable effects of the source nodes.
    pub const fn effects(self) -> EffectSet {
        self.binding.effects
    }

    #[inline]
    /// Combined content-failure behavior of the source nodes.
    pub const fn failure(self) -> FailureBehavior {
        self.binding.failure
    }

    #[inline]
    /// Exact canonical source identity, absent when any source semantics are opaque.
    pub const fn identity(self) -> Option<&'a super::definition::FusionIdentity> {
        self.fusion.identity.as_ref()
    }

    /// Reports the metadata admission clauses layout and structured regions share: fusion
    /// enabled, an identified pure region with rewrites, inputs and outputs, fresh
    /// output aliases, and F32 specs on the CPU device.
    pub(super) fn admits_fresh_f32_cpu(self, runtime: &Runtime) -> bool {
        runtime.catalog().fusion
            && self.identity().is_some()
            && self.effects().is_pure()
            && self.limits().rewrites != 0
            && !self.outputs().is_empty()
            && !self.inputs().is_empty()
            && self
                .aliases()
                .iter()
                .all(|alias| *alias == OutputAlias::Fresh)
            && self.specs().iter().all(|spec| {
                spec.dtype == crate::F32_DTYPE.identity()
                    && runtime
                        .cpu_device()
                        .is_some_and(|device| device.identity() == spec.device)
            })
    }
}

#[derive(Debug)]
pub(super) struct Binding {
    specs: Vec<TensorSpec>,
    uses: Vec<usize>,
    saves: Vec<RegionSave>,
    aliases: Vec<OutputAlias>,
    effects: EffectSet,
    failure: FailureBehavior,
}

impl Binding {
    #[inline]
    pub(super) const fn region<'a>(&'a self, fusion: &'a Fusion) -> Region<'a> {
        Region {
            fusion,
            binding: self,
        }
    }

    pub(super) fn check_derivatives(
        &self,
        fusion: &Fusion,
        inputs: &[&crate::Tensor],
    ) -> Result<(), TensorError> {
        if fusion.catalog.gradient_support() == super::GradientSupport::None {
            return Err(TensorError::catalog(
                "restricted catalog does not support gradients",
            ));
        }

        let mut tracked: Vec<_> = inputs.iter().map(|input| input.track().is_some()).collect();
        for node in &fusion.nodes {
            let descriptor = fusion
                .catalog
                .operation(node.descriptor)
                .expect("registered source");
            let recording = node.inputs.iter().any(|slot| tracked[slot.index]);

            if recording && descriptor.differentiation().is_none() {
                return Err(describe_input_error(
                    descriptor.identity().name,
                    node.inputs
                        .iter()
                        .map(|slot| self.specs[slot.index].as_borrowed()),
                    TensorError::gradient("tracked operation has no derivative declaration"),
                ));
            }

            if recording
                && descriptor
                    .differentiation()
                    .is_some_and(|rule| rule.edges.len() < node.inputs.len())
            {
                return Err(describe_input_error(
                    descriptor.identity().name,
                    node.inputs
                        .iter()
                        .map(|slot| self.specs[slot.index].as_borrowed()),
                    TensorError::gradient("derivative declaration does not cover this input arity"),
                ));
            }

            let outputs_tracked = recording
                && descriptor.differentiation().is_some_and(|rule| {
                    node.inputs.iter().enumerate().any(|(ordinal, slot)| {
                        tracked[slot.index]
                            && rule
                                .edges
                                .recorded_edge(ordinal, rule.requested_save.is_some())
                    })
                });

            tracked.extend(std::iter::repeat_n(outputs_tracked, node.outputs.len()));
        }

        Ok(())
    }
}

pub(super) fn bind_nodes(
    fusion: &Fusion,
    mut specs: Vec<TensorSpec>,
) -> Result<Binding, TensorError> {
    let mut effects = EffectSet::PURE;
    let mut failure = FailureBehavior::ContentTotal;
    let mut aliases: Vec<_> = (0..specs.len())
        .map(|input| OutputAlias::ViewOf {
            input: input as u16,
        })
        .collect();
    let mut saves = Vec::new();

    for node in &fusion.nodes {
        let descriptor = fusion
            .catalog
            .operation(node.descriptor)
            .expect("registered source");
        let inferred = infer_node(&fusion.catalog, node, &specs)?;

        if inferred.len() != node.outputs.len() {
            return Err(TensorError::catalog(
                "fusion output topology changed at binding",
            ));
        }

        effects = effects.union(descriptor.effects());
        if descriptor.failure().is_content_fallible() {
            failure = FailureBehavior::ContentFallible;
        }

        for alias in descriptor.aliases() {
            aliases.push(match *alias {
                OutputAlias::Fresh => OutputAlias::Fresh,
                OutputAlias::ViewOf { input } => aliases[node.inputs[input as usize].index],
            });
        }

        if let Some(rule) = descriptor.differentiation() {
            for (ordinal, slot) in node.inputs.iter().enumerate() {
                let kind = if rule.save.inputs.contains(ordinal) || rule.requested_save.is_some() {
                    SaveKind::Tensor
                } else if rule.edges.contains(ordinal) {
                    SaveKind::Layout
                } else {
                    SaveKind::None
                };

                if kind != SaveKind::None {
                    saves.push(RegionSave { slot: *slot, kind });
                }
            }

            for (ordinal, slot) in node.outputs.iter().enumerate() {
                if rule.save.outputs.contains(ordinal) || rule.requested_save.is_some() {
                    saves.push(RegionSave {
                        slot: *slot,
                        kind: SaveKind::Tensor,
                    });
                }
            }
        }

        if inferred.iter().any(|spec| spec.rank() > fusion.limits.rank) {
            return Err(TensorError::catalog(
                "fusion rank budget exceeded at binding",
            ));
        }

        specs.extend(inferred);
    }

    if let Some(training) = &fusion.training {
        saves = training.saves.to_vec();
    }

    let mut uses = vec![0; specs.len()];
    for node in &fusion.nodes {
        for input in &node.inputs {
            uses[input.index] += 1;
        }
    }

    for output in &fusion.outputs {
        uses[output.index] += 1;
    }

    let aliases = fusion
        .outputs
        .iter()
        .map(|slot| aliases[slot.index])
        .collect();

    Ok(Binding {
        specs,
        uses,
        saves,
        aliases,
        effects,
        failure,
    })
}

pub(super) fn infer_node(
    catalog: &Catalog,
    node: &RegionNode,
    specs: &[TensorSpec],
) -> Result<Vec<TensorSpec>, TensorError> {
    node.operation.validate_snapshot()?;

    let descriptor = catalog
        .operation(node.descriptor)
        .expect("registered source");

    let mut inputs: Vec<_> = node
        .inputs
        .iter()
        .map(|slot| specs[slot.index].clone())
        .collect();

    if descriptor.promotion() != Promotion::Exact
        && inputs.len() == 2
        && inputs[0].dtype != inputs[1].dtype
    {
        if descriptor.promotion() == Promotion::PairwiseDifference
            && inputs
                .iter()
                .any(|input| input.dtype == crate::dtype::BOOL_DTYPE.identity())
        {
            return Err(TensorError::catalog(
                "fusion difference with a bool operand is not supported",
            ));
        }

        let dtype = catalog
            .result_dtype(
                descriptor.promotion(),
                [
                    (inputs[0].dtype, inputs[0].shape().is_empty()),
                    (inputs[1].dtype, inputs[1].shape().is_empty()),
                ],
            )
            .ok_or_else(|| TensorError::catalog("fusion promotion is not installed"))?;

        if descriptor.promotion().integral_only() && catalog.is_real_float(dtype) {
            return Err(TensorError::catalog(
                "fusion integral promotion requires an explicit cast",
            ));
        }

        let installed = catalog
            .dtype(catalog.lookup_dtype(dtype).expect("installed promotion"))
            .expect("installed dtype");

        for input in &mut inputs {
            if input.dtype != dtype {
                input.layout = Layout::from_shape(input.shape(), installed.element_stride())?;
                input.dtype = dtype;
            }
        }
    }

    let borrowed: Vec<_> = inputs.iter().map(TensorSpec::as_borrowed).collect();
    check_registered_inputs(catalog, descriptor, &borrowed)?;

    let outputs = descriptor
        .infer(node.operation.attributes(), &borrowed)
        .map_err(|error| {
            describe_input_error(descriptor.identity().name, borrowed.iter().copied(), error)
        })?;

    if outputs.len() != descriptor.aliases().len() {
        return Err(TensorError::catalog(
            "fusion inferred output arity mismatch",
        ));
    }

    let deferred = resolve_outputs(catalog, outputs, (&borrowed, descriptor.aliases()))?;
    Ok(deferred
        .into_iter()
        .map(|output| {
            TensorSpec::new(
                catalog
                    .dtype(output.dtype)
                    .expect("checked dtype")
                    .identity(),
                output.layout,
                output.device.identity(),
            )
        })
        .collect())
}

pub(super) fn validate_spec(catalog: &Catalog, spec: &TensorSpec) -> Result<(), TensorError> {
    let dtype = catalog
        .lookup_dtype(spec.dtype)
        .and_then(|id| catalog.dtype(id))
        .ok_or_else(|| TensorError::catalog("fusion input dtype is not installed"))?;

    if dtype.element_stride() != spec.layout.element_stride()
        || catalog.lookup_device(spec.device).is_none()
    {
        return Err(TensorError::catalog(
            "fusion input representation is not installed",
        ));
    }
    Ok(())
}

pub(super) fn identity(fusion: &Fusion) -> Option<super::definition::FusionIdentity> {
    // Length prefixes distinguish concatenations, ordinals preserve repeated edges.
    fn word(bytes: &mut Vec<u8>, value: usize) {
        bytes.extend_from_slice(&(value as u64).to_le_bytes());
    }

    fn field(bytes: &mut Vec<u8>, value: &[u8]) {
        word(bytes, value.len());
        bytes.extend_from_slice(value);
    }

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&fusion.catalog.numerics().bits().to_le_bytes());
    word(&mut bytes, fusion.inputs.len());

    for input in &fusion.inputs {
        field(&mut bytes, input.spec.dtype.name.as_bytes());
        field(&mut bytes, input.spec.dtype.version.as_bytes());
        field(&mut bytes, input.spec.device.name.as_bytes());
        field(&mut bytes, input.spec.device.version.as_bytes());
        field(&mut bytes, input.spec.device.context.as_bytes());
        word(&mut bytes, input.spec.rank());
        word(&mut bytes, input.spec.layout.element_stride());

        if let Some(dimensions) = &input.dimensions {
            bytes.push(1);
            for dimension in dimensions {
                match *dimension {
                    super::Dimension::Fixed(extent) => {
                        bytes.push(0);
                        word(&mut bytes, extent);
                    }
                    super::Dimension::Runtime(label) => {
                        bytes.push(1);
                        word(&mut bytes, label as usize);
                    }
                }
            }
        } else {
            bytes.push(0);
            word(&mut bytes, input.spec.layout.byte_offset());

            for (&extent, &stride) in input
                .spec
                .shape()
                .iter()
                .zip(input.spec.layout.byte_strides())
            {
                word(&mut bytes, extent);
                bytes.extend_from_slice(&(stride as i64).to_le_bytes());
            }
        }
    }

    word(&mut bytes, fusion.nodes.len());
    for node in &fusion.nodes {
        field(&mut bytes, node.identity.name.as_bytes());
        field(&mut bytes, node.identity.version.as_bytes());
        field(&mut bytes, node.key.as_ref()?.as_bytes());
        word(&mut bytes, node.inputs.len());
        for slot in &node.inputs {
            word(&mut bytes, slot.index);
        }
        word(&mut bytes, node.outputs.len());
    }

    word(&mut bytes, fusion.outputs.len());
    for slot in &fusion.outputs {
        word(&mut bytes, slot.index);
    }

    if let Some(training) = &fusion.training {
        field(&mut bytes, b"compositional-training/v1");
        word(&mut bytes, training.demand.len());
        for &ordinal in &training.demand {
            word(&mut bytes, ordinal);
        }
        word(&mut bytes, training.steps.len());
        for step in &training.steps {
            word(&mut bytes, step.node);
            word(&mut bytes, step.demand.len());
            for &ordinal in &step.demand {
                word(&mut bytes, ordinal);
            }
            word(&mut bytes, step.saves.len());
            for &(origin, slot, kind) in &step.saves {
                word(&mut bytes, origin.kind() as usize);
                word(&mut bytes, origin.ordinal());
                word(&mut bytes, slot);
                word(&mut bytes, kind as usize);
            }
        }
    }

    Some(super::definition::FusionIdentity {
        catalog: fusion.catalog.token(),
        key: OperationKey::new(bytes),
    })
}
