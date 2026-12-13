//! Typed, deterministic, bounded lowering registration.
use crate::plan::{Fusion, Plan, Region, structured_discovery::CAPTURE_FLOOR_ELEMENTS};
use crate::runtime::ProviderIdentity;
use crate::{Runtime, RuntimeBuilder, TensorError};

/// L2 cache bytes assumed when the hardware reports none.
const DEFAULT_L2_BYTES: u64 = 4 * 1024 * 1024;

/// Stable implementation identity, separate from source operation identities.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LoweringIdentity {
    /// Stable implementation name.
    pub name: &'static str,
    /// Version of the replacement's semantics and implementation.
    pub version: &'static str,
}

/// Registration metadata of a [`Lowering`]. Higher priority is tried first; equal
/// priorities are rejected at registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LoweringSpec {
    /// Identity of the registered replacement.
    pub identity: LoweringIdentity,
    /// Provider that owns the replacement.
    pub provider: ProviderIdentity,
    /// Selection priority; larger values are visited first.
    pub priority: i32,
}

/// Typed metadata-only source replacement for a matched region. No tensor contents are
/// available.
///
/// Registrations are visited in descending priority, capped by `Region::limits().candidates`.
/// A decline consumes one visit; a match or an error stops the search. Ordinary tracked
/// applications expand the source instead. Compiled training may call this hook with its
/// explicit pruned save contract before recording a composite node.
///
/// # Stability
///
/// Preview, including [`LoweringIdentity`] and [`LoweringSpec`]: this planning extension
/// surface may change in a 0.x release.
///
/// # Safety
///
/// A returned plan must implement every source operation with identical numerical,
/// error-order and observable output semantics, including repeated edges, fanout and
/// unreturned fallible operations. Matching includes exact identity and version, typed
/// canonical attributes, maps and numerical permissions; unknown semantics must decline.
/// Shape checks cannot prove this equivalence. Raw numeric code additionally implements
/// [`Kernel`](crate::kernel::Kernel)'s initialization, alias and effect contract.
///
/// Matching must respect `Region::limits`, remain a bounded metadata pass, and never
/// execute tensor kernels or effects or recursively apply a definition.
pub unsafe trait Lowering: Send + Sync + 'static {
    /// Lowers a matched region to a plan, or declines with `None`.
    ///
    /// # Errors
    ///
    /// Any [`TensorError`]; it stops the search for a lowering.
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError>;
}

pub(crate) struct LoweringDescriptor {
    spec: LoweringSpec,
    lowering: Box<dyn Lowering>,
}

impl LoweringDescriptor {
    #[inline]
    pub(crate) const fn provider(&self) -> ProviderIdentity {
        self.spec.provider
    }

    #[inline]
    pub(crate) const fn identity(&self) -> LoweringIdentity {
        self.spec.identity
    }
}

impl std::fmt::Debug for LoweringDescriptor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_tuple("Lowering").field(&self.spec).finish()
    }
}

impl RuntimeBuilder {
    /// Registers a lowering.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if an identity or the provider version is
    /// empty, or the identity or priority duplicates an earlier registration.
    pub fn register_lowering<L: Lowering>(
        &mut self,
        spec: LoweringSpec,
        lowering: L,
    ) -> Result<(), TensorError> {
        if spec.identity.name.is_empty()
            || spec.identity.version.is_empty()
            || spec.provider.version.is_empty()
        {
            return Err(TensorError::catalog("lowering identity must be nonempty"));
        }

        if self.lowerings.iter().any(|entry| {
            entry.spec.identity == spec.identity || entry.spec.priority == spec.priority
        }) {
            return Err(TensorError::catalog(
                "duplicate lowering identity or priority tie",
            ));
        }

        self.lowerings.push(LoweringDescriptor {
            spec,
            lowering: Box::new(lowering),
        });
        self.lowerings
            .sort_by_key(|entry| std::cmp::Reverse(entry.spec.priority));
        Ok(())
    }
}

impl Fusion {
    /// Visits a priority-ordered prefix and selects the first validated lowering.
    pub(super) fn make_up(
        &self,
        runtime: &Runtime,
        region: Region<'_>,
    ) -> Result<Option<Plan>, TensorError> {
        if !runtime.catalog().fusion
            || !runtime.dispatch_mode().is_automatic()
            || !region.effects().is_pure()
            || region.outputs().is_empty()
            || self.identity.is_none()
            || self.limits.rewrites == 0
        {
            return Ok(None);
        }

        for candidate in runtime
            .catalog()
            .lowerings
            .iter()
            .take(self.limits.candidates)
        {
            if let Some(plan) = candidate.lowering.lower(region, runtime)? {
                self.validate_plan(region, &plan)?;
                return Ok(Some(plan));
            }
        }

        Ok(None)
    }

    pub(super) fn validate_plan(&self, region: Region<'_>, plan: &Plan) -> Result<(), TensorError> {
        if plan.operation().catalog() != self.catalog.token()
            || plan.inputs() != region.inputs()
            || plan.numerics() != region.numerics()
            || plan.failure() != region.failure()
            || plan.aliases() != region.aliases()
            || plan.outputs().len() != self.outputs.len()
        {
            return Err(TensorError::catalog(
                "lowering changed input, numerics, failure, alias or output contract",
            ));
        }

        for (actual, slot) in plan.outputs().iter().zip(self.outputs.iter()) {
            if actual != &region.specs()[slot.index()] {
                return Err(TensorError::catalog(
                    "lowering changed an escaping output map",
                ));
            }
        }

        Ok(())
    }
}

/// Fuse a pure elementwise chain into one fused region (`make_up`).
/// All declines precede mutation; no invocation data enters the artifact.
pub(crate) fn make_up(
    root: &std::rc::Rc<crate::execution::Value>,
) -> Option<(
    std::sync::Arc<super::Executable>,
    crate::consist::Consist<std::rc::Rc<crate::execution::Value>>,
)> {
    let runtime = root.runtime();

    if runtime.catalog().fusion
        && runtime.dispatch_mode().is_automatic()
        && let Some(found) = super::reduction::discover_structured(root)
    {
        return Some(found);
    }

    if !runtime.catalog().fusion
        || !runtime.dispatch_mode().is_automatic()
        || root.layout().numel() < CAPTURE_FLOOR_ELEMENTS
        || !root.layout().is_contiguous()
        || root.layout().rank() > super::FusionLimits::DEFAULT.rank
    {
        return None;
    }

    runtime
        .plan_fusion(|| super::tiled::discover_tiled(root))
        .flatten()
}

/// Cold discovery must amortize capture before any owned metadata is allocated.
/// The four-buffer footprint estimates a binary chain's owner-cache pressure;
/// unknown L2 uses a conservative 4 MiB estimate, not a measured traffic claim.
/// Explicit retained capture remains available below this admission floor.
pub(crate) fn automatic(
    root: &std::rc::Rc<crate::execution::Value>,
) -> Option<(
    std::sync::Arc<super::Executable>,
    crate::consist::Consist<std::rc::Rc<crate::execution::Value>>,
)> {
    let runtime = root.runtime();
    let numel = root.layout().numel();

    if (numel <= 1 || numel >= CAPTURE_FLOOR_ELEMENTS)
        && runtime.catalog().fusion
        && runtime.dispatch_mode().is_automatic()
        && let Some(found) = super::reduction::discover_structured(root)
    {
        return Some(found);
    }

    if !runtime.catalog().fusion || !runtime.dispatch_mode().is_automatic() {
        return None;
    }

    let bytes = (numel as u64).saturating_mul(4);

    if bytes < crate::kernel::team_budget::ISSUED_BYTES_PER_WORKER * 2 {
        return None;
    }

    let workers = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client()) as u32;

    let admitted = if workers > 1 {
        crate::kernel::team_budget::bandwidth_workers(bytes, workers) > 1
    } else {
        let l2 = runtime
            .cpu_hardware()
            .cache_groups()
            .iter()
            .filter(|group| group.level() == 2)
            .filter_map(|group| group.size_bytes())
            .min()
            .unwrap_or(DEFAULT_L2_BYTES);

        bytes.saturating_mul(4) >= l2
    };

    admitted.then(|| make_up(root)).flatten()
}
