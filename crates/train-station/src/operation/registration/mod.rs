//! Frozen operation descriptors and checked typed registration adapters.

use std::any::{Any, TypeId};
use std::fmt::{Debug, Formatter};

use crate::dtype::CatalogToken;
use crate::error::TensorError;
use crate::gradtrack::SaveSet;
use crate::layout::Layout;
use crate::operation::{
    Arity, EffectSet, FailureBehavior, FusionBarrier, InferredOutputs, Operation, OperationDomain,
    OperationKey, OperationSpec, OutputAlias, Promotion, RankConstraint, TensorSpec,
};
use crate::runtime::{Catalog, RuntimeBuilder};

/// In-process operation identity: registered name plus semantic version.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OperationIdentity {
    /// Registered operation name.
    pub name: &'static str,
    /// Semantic contract version for this name.
    pub version: &'static str,
}

/// Catalog-local operation index. Pair with the issuing catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CatalogOpId {
    catalog: CatalogToken,
    index: u32,
}

impl CatalogOpId {
    pub(crate) const fn new(catalog: CatalogToken, index: u32) -> Self {
        Self { catalog, index }
    }

    #[inline]
    /// Token of the catalog that issued this index.
    pub const fn catalog(self) -> CatalogToken {
        self.catalog
    }

    #[inline]
    /// Descriptor position within the issuing catalog.
    pub const fn index(self) -> u32 {
        self.index
    }
}

type InferFn = fn(&dyn Any, &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError>;
type KeyFn = fn(&dyn Any) -> Result<Option<OperationKey>, TensorError>;

/// Frozen inference, identity, failure and derivative contract of a registered operation.
// Cache-line alignment keeps placement from adding lines to descriptor reads.
#[repr(align(64))]
pub struct OperationDescriptor {
    identity: OperationIdentity,
    catalog: CatalogToken,
    index: u32,
    domain: OperationDomain,
    effects: EffectSet,
    failure: FailureBehavior,
    promotion: Promotion,
    input_arity: Arity,
    aliases: Box<[OutputAlias]>,
    infer: InferFn,
    key: KeyFn,
    operation_type: TypeId,
    attributes_type: TypeId,
    /// Kernel indexes in selection order: `Any` kernels, then `Integral`/`Complex` ones from
    /// `nonreal_from`.
    kernel_candidates: Box<[u32]>,
    nonreal_from: u16,
    /// Fixed attribute footprint; MAX bypasses unknown owned memory.
    pub(crate) attribute_bytes: u32,
    differentiation: Option<&'static crate::gradtrack::DifferentiationVTable>,
}

impl OperationDescriptor {
    #[inline]
    /// Registered name and semantic version.
    pub const fn identity(&self) -> OperationIdentity {
        self.identity
    }

    #[inline]
    /// Catalog-qualified index of this descriptor.
    pub const fn id(&self) -> CatalogOpId {
        CatalogOpId::new(self.catalog, self.index)
    }

    #[inline]
    /// Accepted input dtype, device and rank domains.
    pub const fn domain(&self) -> OperationDomain {
        self.domain
    }

    #[inline]
    /// Declared external effects.
    pub const fn effects(&self) -> EffectSet {
        self.effects
    }

    #[inline]
    /// Declared content-failure behavior.
    pub const fn failure(&self) -> FailureBehavior {
        self.failure
    }

    #[inline]
    /// Mixed-dtype admission and conversion policy.
    pub const fn promotion(&self) -> Promotion {
        self.promotion
    }

    #[inline]
    /// Region boundary required by the effects and failure contracts.
    pub const fn fusion_barrier(&self) -> FusionBarrier {
        FusionBarrier::from_contracts(self.effects, self.failure)
    }

    #[inline]
    /// Accepted number of input tensors.
    pub const fn input_arity(&self) -> Arity {
        self.input_arity
    }

    #[inline]
    /// Declared storage relationship of each output to the inputs.
    pub fn aliases(&self) -> &[OutputAlias] {
        &self.aliases
    }

    #[inline]
    /// Rust type expected by the erased attribute adapters.
    pub const fn attributes_type(&self) -> TypeId {
        self.attributes_type
    }

    #[inline]
    /// Rust operation type associated with this registration.
    pub const fn operation_type(&self) -> TypeId {
        self.operation_type
    }

    pub(crate) fn set_differentiation(
        &mut self,
        differentiation: Option<&'static crate::gradtrack::DifferentiationVTable>,
    ) {
        self.differentiation = differentiation;
    }

    /// Whether a first-order derivative rule is registered for this operation.
    #[inline]
    pub const fn is_differentiable(&self) -> bool {
        self.differentiation.is_some()
    }

    /// Whether the registered first-order rule can record an edge to any input.
    ///
    /// A rule with no edges (comparisons, `all`, `any`, `argmin`, `argmax`) only declares the
    /// operation detached: its result never carries a gradient to an input.
    #[inline]
    pub const fn has_derivative_edges(&self) -> bool {
        let Some(rule) = self.differentiation else {
            return false;
        };

        match rule.edges {
            SaveSet::None(_) => false,
            SaveSet::All(len) => len > 0,
            // A request can name bitset ordinals past 31, so a longer set has members.
            SaveSet::Bits { len, bits } => bits != 0 || len > 32,
            SaveSet::Mask(mask) => {
                let mut index = mask.len();
                while index > 0 {
                    index -= 1;
                    if mask[index] {
                        return true;
                    }
                }
                false
            }
        }
    }

    #[inline]
    pub(crate) fn differentiation(
        &self,
    ) -> Option<&'static crate::gradtrack::DifferentiationVTable> {
        self.differentiation
    }

    /// Infers output metadata through the registered operation after checking the attribute
    /// type.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if `attributes` is not this operation's
    /// attribute type; otherwise any error from [`Operation::infer`].
    pub fn infer(
        &self,
        attributes: &dyn Any,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        (self.infer)(attributes, inputs)
    }

    /// Returns the operation's canonical cache key for `attributes`, or `Ok(None)` for a valid
    /// uncacheable operation.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if `attributes` is not this operation's
    /// attribute type.
    pub fn key(&self, attributes: &dyn Any) -> Result<Option<OperationKey>, TensorError> {
        (self.key)(attributes)
    }

    /// Installs the ordered candidates: every
    /// [`KernelDomain::Any`](crate::kernel::KernelDomain::Any) kernel first, then every
    /// integral/complex kernel from `nonreal_from`. Both live directly on the descriptor so its
    /// size, which the catalog indexes by, does not grow.
    pub(crate) fn set_kernel_candidates(&mut self, candidates: Box<[u32]>, nonreal_from: u16) {
        debug_assert!(nonreal_from as usize <= candidates.len());
        self.kernel_candidates = candidates;
        self.nonreal_from = nonreal_from;
    }

    /// Every candidate: the list a forced identity is searched in.
    #[inline]
    pub(crate) fn all_candidates(&self) -> &[u32] {
        &self.kernel_candidates
    }

    /// Whether some kernel belongs to a non-real band. Operations without one pay one comparison.
    #[inline]
    pub(crate) fn has_nonreal_candidates(&self) -> bool {
        (self.nonreal_from as usize) < self.kernel_candidates.len()
    }

    /// The `Any` prefix: the candidates of a call whose first input is a real floating dtype.
    #[inline]
    pub(crate) fn without_nonreal_candidates(&self) -> &[u32] {
        &self.kernel_candidates[..self.nonreal_from as usize]
    }
}

impl Debug for OperationDescriptor {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OperationDescriptor")
            .field("identity", &self.identity)
            .field("domain", &self.domain)
            .field("effects", &self.effects)
            .field("failure", &self.failure)
            .field("input_arity", &self.input_arity)
            .field("aliases", &self.aliases)
            .finish_non_exhaustive()
    }
}

impl RuntimeBuilder {
    /// Registers a typed operation and returns its catalog index.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the identity name or version is empty,
    /// a rank constraint has `min > max`, an output alias names an input outside the declared
    /// arity, `spec.failure` differs from [`Operation::FAILURE`], or the identity or Rust operation
    /// type is already registered.
    pub fn register_operation<O: Operation>(
        &mut self,
        spec: OperationSpec,
    ) -> Result<CatalogOpId, TensorError> {
        validate_operation_spec(spec)?;
        if spec.failure != O::FAILURE {
            return Err(TensorError::catalog(
                "failure behavior must match the typed Operation::FAILURE declaration",
            ));
        }
        if self.operations.iter().any(|existing| {
            existing.identity() == spec.identity || existing.operation_type() == TypeId::of::<O>()
        }) {
            return Err(TensorError::catalog(
                "duplicate operation identity or Rust type",
            ));
        }

        let index =
            crate::runtime::catalog_index(self.operations.len(), "operation catalog overflowed")?;
        let id = CatalogOpId::new(self.token, index);

        self.operations.push(OperationDescriptor {
            identity: spec.identity,
            catalog: self.token,
            index,
            domain: spec.domain,
            effects: spec.effects,
            failure: spec.failure,
            promotion: O::PROMOTION,
            input_arity: spec.input_arity,
            aliases: Box::from(spec.aliases),
            infer: infer_adapter::<O>,
            key: key_adapter::<O>,
            attribute_bytes: if std::mem::needs_drop::<O::Attributes>() {
                u32::MAX
            } else {
                std::mem::size_of::<O::Attributes>().min(u32::MAX as usize) as u32
            },
            operation_type: TypeId::of::<O>(),
            attributes_type: TypeId::of::<O::Attributes>(),
            kernel_candidates: Box::from([]),
            nonreal_from: 0,
            differentiation: None,
        });

        Ok(id)
    }

    /// Looks up a registered operation by its versioned public identity.
    #[inline]
    pub fn lookup_operation(&self, identity: OperationIdentity) -> Option<&OperationDescriptor> {
        self.operations
            .iter()
            .find(|operation| operation.identity() == identity)
    }
}

impl Catalog {
    /// Looks up the exact registered Rust operation and its versioned descriptor.
    #[inline]
    pub fn operation_for<O: Operation>(&self) -> Option<&OperationDescriptor> {
        self.operation_types
            .get(&TypeId::of::<O>())
            .map(|&index| &self.operations[index as usize])
    }

    #[inline]
    /// All frozen operation descriptors in catalog index order.
    pub fn operations(&self) -> &[OperationDescriptor] {
        &self.operations
    }

    #[inline]
    /// Looks up an index, returning `None` for another catalog or an absent index.
    pub fn operation(&self, id: CatalogOpId) -> Option<&OperationDescriptor> {
        if id.catalog() != self.token() {
            return None;
        }
        self.operations.get(id.index() as usize)
    }

    /// Looks up a frozen operation by its exact name and semantic version.
    pub fn lookup_operation(&self, identity: OperationIdentity) -> Option<&OperationDescriptor> {
        self.operations
            .iter()
            .find(|operation| operation.identity() == identity)
    }
}

fn infer_adapter<O: Operation>(
    attributes: &dyn Any,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let attributes = attributes
        .downcast_ref::<O::Attributes>()
        .ok_or_else(|| TensorError::catalog("operation attribute type mismatch"))?;
    O::infer(attributes, inputs)
}

fn key_adapter<O: Operation>(attributes: &dyn Any) -> Result<Option<OperationKey>, TensorError> {
    let attributes = attributes
        .downcast_ref::<O::Attributes>()
        .ok_or_else(|| TensorError::catalog("operation attribute type mismatch"))?;
    Ok(O::key(attributes))
}

fn validate_operation_spec(spec: OperationSpec) -> Result<(), TensorError> {
    if spec.identity.name.is_empty() {
        return Err(TensorError::catalog("operation name must be nonempty"));
    }
    if spec.identity.version.is_empty() {
        return Err(TensorError::catalog("operation version must be nonempty"));
    }
    if let RankConstraint::Inclusive { min, max } = spec.domain.ranks
        && min > max
    {
        return Err(TensorError::catalog(
            "rank constraint minimum exceeds maximum",
        ));
    }
    for alias in spec.aliases {
        let OutputAlias::ViewOf { input } = *alias else {
            continue;
        };
        if let Arity::Exact(count) = spec.input_arity
            && input >= count
        {
            return Err(TensorError::catalog(
                "output alias input is outside declared arity",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<OperationIdentity>();
const _: () = assert_send_sync::<CatalogOpId>();
const _: () = assert_send_sync::<OperationKey>();
const _: () = assert_send_sync::<OperationDescriptor>();
const _: () = assert_send_sync::<TensorSpec<&Layout>>();
