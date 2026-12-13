//! Checked, data-free compositions with fixed or shared runtime dimensions.
use std::any::Any;
use std::sync::Arc;

#[cfg(doc)]
use crate::ErrorKind;

use crate::dtype::{CatalogToken, DtypeIdentity};
use crate::operation::{FromTensors, Operation, OperationKey, TensorSpec};
use crate::plan::region::RegionNode;
use crate::runtime::{Catalog, DeviceIdentity};
use crate::tensor::Layout;
use crate::{Runtime, Tensor, TensorError};
/// One declared dimension; equal runtime labels must bind to equal extents.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Dimension {
    /// Extent fixed when the definition is authored.
    Fixed(usize),
    /// Runtime extent shared by all axes carrying the same label.
    Runtime(u32),
}

/// Definition-local value, including an output ordinal of a multi-output node.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Slot {
    pub(super) owner: CatalogToken,
    pub(super) index: usize,
}

impl Slot {
    #[inline]
    /// Value index within the issuing definition.
    pub const fn index(self) -> usize {
        self.index
    }
}

/// Finite owner-local construction and single-pass matching budgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FusionLimits {
    /// Maximum source operation nodes.
    pub nodes: usize,
    /// Maximum external and produced value slots.
    pub slots: usize,
    /// Maximum operand edges, including repeated inputs.
    pub edges: usize,
    /// Canonical key-byte budget; excludes heap owned by operations or captured attributes.
    pub attribute_bytes: usize,
    /// Maximum registered lowerings visited for a replacement.
    pub candidates: usize,
    /// Maximum replacement rewrites admitted by this definition.
    pub rewrites: usize,
    /// Maximum rank of declared and inferred specifications.
    pub rank: usize,
}

impl FusionLimits {
    /// Default finite construction and lowering budgets.
    pub const DEFAULT: Self = Self {
        nodes: 4096,
        slots: 16384,
        edges: 32768,
        attribute_bytes: 1024 * 1024,
        candidates: 32,
        rewrites: 1,
        rank: 64,
    };
}

impl Default for FusionLimits {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Conversion at the typed operation boundary, preserving inferred output order.
pub trait IntoTensors {
    /// Converts typed results to tensors in their declared output order.
    fn into_tensors(self) -> Vec<Tensor>;
}

impl IntoTensors for Tensor {
    #[inline]
    fn into_tensors(self) -> Vec<Tensor> {
        vec![self]
    }
}

impl IntoTensors for Vec<Tensor> {
    #[inline]
    fn into_tensors(self) -> Vec<Tensor> {
        self
    }
}

impl IntoTensors for (Tensor, Tensor) {
    #[inline]
    fn into_tensors(self) -> Vec<Tensor> {
        vec![self.0, self.1]
    }
}

impl IntoTensors for (Tensor, Tensor, Tensor) {
    #[inline]
    fn into_tensors(self) -> Vec<Tensor> {
        vec![self.0, self.1, self.2]
    }
}

impl IntoTensors for () {
    #[inline]
    fn into_tensors(self) -> Vec<Tensor> {
        Vec::new()
    }
}

pub(super) trait DefinitionOperation: Send + Sync {
    fn attributes(&self) -> &dyn Any;
    fn snapshot(&self) -> crate::operation::InvocationAttributes;
    fn validate_snapshot(&self) -> Result<(), TensorError>;
    fn apply(&self, inputs: &[&Tensor], runtime: &Runtime) -> Result<Vec<Tensor>, TensorError>;
    fn duplicate(&self) -> Box<dyn DefinitionOperation>;
    /// Rounded object/attribute bytes; unproven when their ownership cannot be sized.
    fn retained_bytes(&self, catalog: &Catalog) -> super::cache::Footprint;
}

struct TypedOperation<O: Operation> {
    operation: O,
    attributes: O::Attributes,
    replayable: bool,
}

impl<O: Operation + Clone + Send + Sync> DefinitionOperation for TypedOperation<O>
where
    O::Output: FromTensors + IntoTensors,
{
    fn attributes(&self) -> &dyn Any {
        &self.attributes
    }

    fn snapshot(&self) -> crate::operation::InvocationAttributes {
        crate::operation::InvocationAttributes::capture(&self.attributes)
    }

    fn validate_snapshot(&self) -> Result<(), TensorError> {
        if self.replayable && O::key(&self.attributes) != O::key(self.operation.attributes()) {
            return Err(TensorError::catalog(
                "operation clone changed the immutable declaration attributes",
            ));
        }
        Ok(())
    }

    fn apply(&self, inputs: &[&Tensor], runtime: &Runtime) -> Result<Vec<Tensor>, TensorError> {
        Ok(
            crate::operation::apply_in_runtime(self.operation.clone(), inputs, runtime)?
                .into_tensors(),
        )
    }

    fn duplicate(&self) -> Box<dyn DefinitionOperation> {
        Box::new(TypedOperation {
            operation: self.operation.clone(),
            attributes: self.attributes.clone(),
            replayable: self.replayable,
        })
    }

    fn retained_bytes(&self, _: &Catalog) -> super::cache::Footprint {
        // The canonical key is semantic identity, not a storage bound: a type that needs
        // drop may own any amount of heap (spare capacity, shared payloads) that no
        // catalog entry sizes. Only a drop-free type is fully covered by its inline size.
        super::cache::Footprint {
            bytes: super::cache::rounded(size_of::<Self>()),
            proven: !std::mem::needs_drop::<O>() && !std::mem::needs_drop::<O::Attributes>(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct InputDeclaration {
    pub spec: TensorSpec,
    pub dimensions: Option<Box<[Dimension]>>,
}

/// Builder for a [`Fusion`]. Slots may refer only to values already declared or produced.
///
/// Declare every input, then add operations, then call [`Self::finish`].
pub struct FusionBuilder {
    pub(super) catalog: Arc<Catalog>,
    pub(super) owner: CatalogToken,
    pub(super) limits: FusionLimits,
    pub(super) inputs: Vec<InputDeclaration>,
    pub(super) nodes: Vec<RegionNode>,
    pub(super) specs: Vec<TensorSpec>,
    edges: usize,
    attribute_bytes: usize,
}

/// Immutable, data-free operation graph for compilation with [`Runtime::compile`].
///
/// It retains the catalog and operation attributes, never tensors; clones own equal
/// operations and attribute snapshots. Author one with [`Fusion::builder`].
#[derive(Clone)]
pub struct Fusion {
    pub(super) catalog: Arc<Catalog>,
    pub(super) limits: FusionLimits,
    pub(super) inputs: Box<[InputDeclaration]>,
    pub(super) nodes: Box<[RegionNode]>,
    pub(super) outputs: Box<[Slot]>,
    pub(super) identity: Option<FusionIdentity>,
    pub(super) training: Option<Arc<super::training::Training>>,
}

impl Fusion {
    #[inline]
    /// Starts a definition in this runtime's catalog with default budgets.
    pub fn builder(runtime: &Runtime) -> FusionBuilder {
        FusionBuilder::new(runtime, FusionLimits::DEFAULT)
    }

    #[inline]
    /// Construction and matching budgets retained by this definition.
    pub const fn limits(&self) -> FusionLimits {
        self.limits
    }

    #[inline]
    /// Canonical source operations in definition order.
    pub fn nodes(&self) -> &[RegionNode] {
        &self.nodes
    }

    #[inline]
    /// Escaping value slots in public output order.
    pub fn outputs(&self) -> &[Slot] {
        &self.outputs
    }

    /// None denotes opaque non-keyable semantics; those definitions only expand.
    #[inline]
    pub const fn identity(&self) -> Option<&FusionIdentity> {
        self.identity.as_ref()
    }

    #[inline]
    /// Number of external operands required by application.
    pub fn input_count(&self) -> usize {
        self.inputs.len()
    }
}

impl FusionBuilder {
    /// Starts a definition in the runtime's catalog with explicit budgets.
    pub fn new(runtime: &Runtime, limits: FusionLimits) -> Self {
        Self {
            catalog: Arc::clone(runtime.catalog()),
            owner: CatalogToken::next(),
            limits,
            inputs: Vec::new(),
            nodes: Vec::new(),
            specs: Vec::new(),
            edges: 0,
            attribute_bytes: 0,
        }
    }

    #[inline]
    /// Construction and matching budgets of this builder.
    pub const fn limits(&self) -> FusionLimits {
        self.limits
    }

    /// Declares an input with a fixed dtype, layout and device.
    ///
    /// Every input must be declared before the first operation.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if an operation was already added, the rank, slot or arity
    /// budget is exceeded, or the dtype or device is not installed in the catalog.
    pub fn input(&mut self, spec: TensorSpec) -> Result<Slot, TensorError> {
        self.add_input(InputDeclaration {
            spec,
            dimensions: None,
        })
    }

    /// Declares an input of the given dtype and device whose extents are fixed or shared
    /// runtime labels.
    ///
    /// Runtime labels express equality only; inference checks all remaining conditions.
    ///
    /// # Errors
    ///
    /// As [`Self::input`], and [`ErrorKind::Catalog`] if `dimensions` exceeds the rank budget.
    /// Layout construction can also fail with [`ErrorKind::Layout`].
    pub fn input_dimensions(
        &mut self,
        representation: (DtypeIdentity, DeviceIdentity),
        dimensions: &[Dimension],
    ) -> Result<Slot, TensorError> {
        if dimensions.len() > self.limits.rank {
            return Err(TensorError::catalog("fusion rank budget exceeded"));
        }

        let dtype = self
            .catalog
            .lookup_dtype(representation.0)
            .and_then(|id| self.catalog.dtype(id))
            .ok_or_else(|| TensorError::catalog("fusion dtype is not installed"))?;

        let shape: Vec<_> = dimensions
            .iter()
            .map(|dim| match dim {
                Dimension::Fixed(extent) => *extent,
                Dimension::Runtime(_) => 1,
            })
            .collect();

        let spec = TensorSpec::new(
            representation.0,
            Layout::from_shape(&shape, dtype.element_stride())?,
            representation.1,
        );
        self.input_with_dimensions(spec, dimensions)
    }

    /// Declares an input whose `spec` is a valid inference layout and whose extents are
    /// fixed or shared runtime labels.
    ///
    /// # Errors
    ///
    /// As [`Self::input`], and [`ErrorKind::Catalog`] if `dimensions` does not match the
    /// rank of `spec` or a fixed extent differs from the extent in `spec`.
    pub fn input_with_dimensions(
        &mut self,
        spec: TensorSpec,
        dimensions: &[Dimension],
    ) -> Result<Slot, TensorError> {
        let rank_matches = dimensions.len() == spec.rank();
        let has_wrong_fixed_extent = rank_matches
            && dimensions.iter().zip(spec.shape()).any(|(dimension, extent)| {
                matches!(dimension, Dimension::Fixed(expected) if expected != extent)
            });

        if !rank_matches || has_wrong_fixed_extent {
            return Err(TensorError::catalog("invalid fusion dimension declaration"));
        }
        self.add_input(InputDeclaration {
            spec,
            dimensions: Some(dimensions.into()),
        })
    }

    fn add_input(&mut self, declaration: InputDeclaration) -> Result<Slot, TensorError> {
        if !self.nodes.is_empty() {
            return Err(TensorError::catalog(
                "declare every fusion input before operations",
            ));
        }
        if declaration.spec.rank() > self.limits.rank || self.inputs.len() > u16::MAX as usize {
            return Err(TensorError::catalog(
                "fusion input rank or arity budget exceeded",
            ));
        }
        if self.specs.len() >= self.limits.slots {
            return Err(TensorError::catalog("fusion slot budget exceeded"));
        }
        super::region::validate_spec(&self.catalog, &declaration.spec)?;

        let slot = Slot {
            owner: self.owner,
            index: self.specs.len(),
        };

        self.specs.push(declaration.spec.clone());
        self.inputs.push(declaration);
        Ok(slot)
    }

    /// Adds `operation` applied to `inputs` and returns its output slots in output order.
    ///
    /// Inputs must be slots already declared or produced in this definition. Clones of the
    /// definition preserve the captured attributes; discovery runs once on each source
    /// application.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if a node, edge, slot, rank or attribute budget is exceeded, an
    /// input is not a preceding slot of this definition, or the operation is not installed.
    /// Any error from inferring the node's outputs is also returned, for example
    /// [`ErrorKind::Shape`] or [`ErrorKind::Dtype`].
    pub fn operation<O: Operation + Clone + Send + Sync>(
        &mut self,
        operation: O,
        inputs: &[Slot],
    ) -> Result<Vec<Slot>, TensorError>
    where
        O::Output: FromTensors + IntoTensors,
    {
        if self.nodes.len() >= self.limits.nodes
            || inputs.len() > self.limits.edges.saturating_sub(self.edges)
        {
            return Err(TensorError::catalog("fusion construction budget exceeded"));
        }

        if inputs
            .iter()
            .any(|slot| slot.owner != self.owner || slot.index >= self.specs.len())
        {
            return Err(TensorError::catalog(
                "fusion input is not a preceding slot in this definition",
            ));
        }

        let descriptor = self
            .catalog
            .operation_for::<O>()
            .ok_or_else(|| TensorError::catalog("fusion operation is not installed"))?;
        let key = O::key(operation.attributes());
        let key_bytes = key.as_ref().map_or(0, |key| key.as_bytes().len());

        if key_bytes
            > self
                .limits
                .attribute_bytes
                .saturating_sub(self.attribute_bytes)
        {
            return Err(TensorError::catalog("fusion attribute budget exceeded"));
        }

        let mut node = RegionNode {
            descriptor: descriptor.id(),
            identity: descriptor.identity(),
            inputs: inputs.into(),
            outputs: Box::from([]),
            operation: Box::new(TypedOperation {
                attributes: operation.attributes().clone(),
                replayable: key.is_some(),
                operation: operation.clone(),
            }),
            key,
        };

        let outputs = super::region::infer_node(&self.catalog, &node, &self.specs)?;

        if outputs
            .iter()
            .any(|output| output.rank() > self.limits.rank)
        {
            return Err(TensorError::catalog("fusion rank budget exceeded"));
        }

        if outputs.len() > self.limits.slots.saturating_sub(self.specs.len()) {
            return Err(TensorError::catalog("fusion slot budget exceeded"));
        }

        let slots: Vec<_> = (self.specs.len()..self.specs.len() + outputs.len())
            .map(|index| Slot {
                owner: self.owner,
                index,
            })
            .collect();

        node.outputs = slots.clone().into_boxed_slice();
        self.edges += inputs.len();
        self.attribute_bytes += key_bytes;
        self.specs.extend(outputs);
        self.nodes.push(node);

        Ok(slots)
    }

    /// As [`Self::operation`], for an operation that returns one [`Tensor`].
    ///
    /// # Errors
    ///
    /// The errors of [`Self::operation`].
    pub fn operation_single<O>(
        &mut self,
        operation: O,
        inputs: &[Slot],
    ) -> Result<Slot, TensorError>
    where
        O: Operation<Output = Tensor> + Clone + Send + Sync,
    {
        self.operation(operation, inputs)?
            .into_iter()
            .next()
            .ok_or_else(|| TensorError::catalog("fusion operation produced no output slot"))
    }

    /// Freezes the definition with `outputs` as its ordered escaping values.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if an output slot belongs to another definition or does not
    /// exist, or there are more outputs than the slot budget allows.
    pub fn finish(self, outputs: &[Slot]) -> Result<Fusion, TensorError> {
        if outputs.len() > self.limits.slots
            || outputs
                .iter()
                .any(|slot| slot.owner != self.owner || slot.index >= self.specs.len())
        {
            return Err(TensorError::catalog("fusion output slot is invalid"));
        }

        let mut fusion = Fusion {
            catalog: self.catalog,
            limits: self.limits,
            inputs: self.inputs.into_boxed_slice(),
            nodes: self.nodes.into_boxed_slice(),
            outputs: outputs.into(),
            identity: None,
            training: None,
        };

        fusion.identity = super::region::identity(&fusion);
        Ok(fusion)
    }
}

/// Exact source identity in its issuing immutable catalog; hashes only accelerate equality.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct FusionIdentity {
    pub(super) catalog: CatalogToken,
    pub(super) key: OperationKey,
}

impl FusionIdentity {
    #[inline]
    /// Frozen catalog in which this source identity is meaningful.
    pub const fn catalog(&self) -> CatalogToken {
        self.catalog
    }

    #[inline]
    /// Canonical source topology, attributes and representation bytes.
    pub const fn key(&self) -> &OperationKey {
        &self.key
    }
}

impl std::fmt::Debug for Fusion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Fusion")
            .field("inputs", &self.inputs)
            .field("nodes", &self.nodes)
            .field("outputs", &self.outputs)
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for FusionBuilder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FusionBuilder")
            .field("inputs", &self.inputs)
            .field("nodes", &self.nodes)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}
