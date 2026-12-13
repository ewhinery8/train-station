//! Typed generator registration and the owning construction boundary for compiled variants.
//!
//! A [`Generator`] runs only while [`Runtime::compile`](crate::Runtime::compile) builds variants,
//! never when a compiled definition is applied. It returns an owning [`Executable`] or declines
//! before any effect. This `Generator` is unrelated to the random-number generator state used by
//! sampling operations.
use std::fmt;
use std::sync::Arc;

use crate::kernel::{
    CostInput, FallbackReason, KernelConfiguration, KernelIdentity, KernelInput, KernelOutput,
    estimate_cost,
};
use crate::operation::OutputAlias;
use crate::plan::{
    Executable, Extension, Fusion, Plan, Region, clamped_worker_limit,
    compile::tiles::{TileTarget, tile_plan},
    compile::work::RegionWork,
};
use crate::runtime::{CpuFeatures, ProviderIdentity};
use crate::{Runtime, RuntimeBuilder, TensorError};

/// Stable implementation identity of a generator, scoped to its provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GeneratorIdentity {
    /// Stable generator name within its provider.
    pub name: &'static str,
    /// Version of the generator's emitted semantics and implementation.
    pub version: &'static str,
}

/// Registration metadata of a [`Generator`]. Higher priority is tried first; equal
/// priorities are rejected at registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GeneratorSpec {
    /// Generator identity within the provider.
    pub identity: GeneratorIdentity,
    /// Provider that owns this generator.
    pub provider: ProviderIdentity,
    /// Selection priority; larger values are visited first.
    pub priority: i32,
}

/// What a variant is generated for.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GenerationKind {
    /// Exactly these input layouts, with all extents known.
    Exact,
    /// Guarded runtime extents with at least `min_elements` output elements.
    Shape {
        /// Smallest output element count admitted by the generated variant.
        min_elements: usize,
    },
}

/// The checked result of one generator call.
#[derive(Debug)]
pub enum Generation {
    /// A pre-execution decline with a short reason. Nothing was built.
    Declined(&'static str),
    /// An owning executable for this request's catalog and definition.
    Built(Arc<Executable>),
}

/// Typed metadata-only variant provider. No tensor contents are available.
///
/// `generate` may consult only the request (a bound region of the definition) and may
/// not execute tensor kernels or external effects. A built executable must implement
/// the entire definition for every invocation its guards admit: [`GenerationKind::Exact`]
/// executables for exactly the request's input layouts, [`GenerationKind::Shape`]
/// executables for any runtime extents the declared dimensions allow whose output has at
/// least `min_elements`. Construct with the request's builders, which assemble every
/// contract field from the request; any executable is re-validated against the request.
///
/// # Stability
/// Preview, including its registration and generation request and result types: this
/// planning extension surface may change in a 0.x release.
pub trait Generator: Send + Sync + 'static {
    /// Builds a variant for `request`, or declines with [`Generation::Declined`].
    ///
    /// # Errors
    ///
    /// Any [`TensorError`]; compilation records it and continues with the next candidate.
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError>;
}

/// Callable code behind a generated variant, run once per admitted invocation.
///
/// # Safety
/// Implementations promise that [`Self::run`]:
/// - reads only locations reachable through the borrowed input layouts, never retains an
///   input or output pointer past the call and causes no effect other than writing outputs;
/// - writes every logical output element before returning `Ok`, using strict numerics
///   (no contraction, reassociation or fast-math), and on `Err` leaves nothing the caller
///   may observe;
/// - runs on exactly one worker, spawns nothing and holds no `Runtime` or `Rc`.
///
/// The implementation owns its code mapping and frees it in `Drop`, which runs only after
/// the last executable referencing it and every in-flight invocation are gone.
/// [`Self::code_bytes`] reports the retained code and constants truthfully.
pub unsafe trait NativeEntry: fmt::Debug + Send + Sync + 'static {
    /// Computes the outputs from the inputs for one admitted invocation.
    ///
    /// # Errors
    ///
    /// A real execution failure. The invocation fails; nothing reruns and no fallback runs.
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError>;
    /// Bytes of retained code and constants, charged against the compile byte limit.
    fn code_bytes(&self) -> usize;
}

/// Layout contract of a native entry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Applicability {
    /// Admit only invocations whose inputs all have the output's shape and are contiguous.
    pub packed_only: bool,
}

/// Native code and the layouts it accepts.
pub(crate) struct Native {
    pub(crate) entry: Arc<dyn NativeEntry>,
    pub(crate) applicability: Applicability,
    pub(super) work_known: bool,
}

impl fmt::Debug for Native {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Native")
            .field("entry", &self.entry)
            .field("applicability", &self.applicability)
            .finish()
    }
}

/// Bound region and constraints for one variant, valid for one `generate` call.
pub struct GenerationRequest<'a> {
    pub(super) runtime: &'a Runtime,
    pub(super) definition: &'a Arc<Fusion>,
    pub(super) region: Region<'a>,
    pub(super) kind: GenerationKind,
    pub(super) workers: u32,
}

impl fmt::Debug for GenerationRequest<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenerationRequest")
            .field("region", &self.region)
            .field("kind", &self.kind)
            .field("workers", &self.workers)
            .finish_non_exhaustive()
    }
}

impl<'a> GenerationRequest<'a> {
    /// The definition bound to exact layouts, or to a representative shape of the class.
    #[inline]
    pub const fn region(&self) -> Region<'a> {
        self.region
    }

    #[inline]
    /// Exact-layout or guarded-shape request being generated.
    pub const fn kind(&self) -> GenerationKind {
        self.kind
    }

    /// Worker count the variant should be sized for (1 for an exact request).
    #[inline]
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    /// Instruction sets the frozen catalog permits; emit nothing that needs more.
    #[inline]
    pub fn cpu_features(&self) -> CpuFeatures {
        self.runtime.catalog().cpu_features()
    }

    /// Builds the built-in interpreted-tile variant, or declines when no tile schedule beats
    /// the source operations.
    ///
    /// # Errors
    ///
    /// Planning failures from kernel selection.
    pub fn interpreted_tiles(&self) -> Result<Generation, TensorError> {
        let target = TileTarget {
            definition: self.definition,
            exact: self.kind == GenerationKind::Exact,
            workers: if self.kind == GenerationKind::Exact {
                u32::MAX
            } else {
                self.workers
            },
        };

        match tile_plan(self.runtime, self.region, target)? {
            Some(plan) => Ok(Generation::Built(plan.into_executable(self.runtime)?)),
            None => Ok(Generation::Declined(
                "no interpreted tile schedule beats the source operations",
            )),
        }
    }

    /// Wraps native code as an executable for this request; the crate assembles the plan.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) unless the region is pure, has no outputs
    /// aliasing inputs, keeps every operand and output on the CPU, and has at least one operation
    /// and output (exactly one for a [`GenerationKind::Shape`] request).
    pub fn native(
        &self,
        entry: impl NativeEntry,
        applicability: Applicability,
    ) -> Result<Arc<Executable>, TensorError> {
        let region = self.region;
        let device = self
            .runtime
            .cpu_device()
            .ok_or_else(|| TensorError::catalog("native entries run on the CPU device"))?;

        let outputs: Vec<_> = region
            .outputs()
            .iter()
            .map(|slot| region.specs()[slot.index()].clone())
            .collect();
        let terminal = region
            .nodes()
            .last()
            .ok_or_else(|| TensorError::catalog("native entries need an operation"))?;

        if outputs.is_empty()
            || !region.effects().is_pure()
            || region
                .aliases()
                .iter()
                .any(|alias| *alias != OutputAlias::Fresh)
            || outputs
                .iter()
                .chain(region.inputs())
                .any(|spec| spec.device != device.identity())
            || (matches!(self.kind, GenerationKind::Shape { .. }) && outputs.len() != 1)
        {
            return Err(TensorError::catalog(
                "native entries require pure, fresh, CPU, single-shape-output regions",
            ));
        }

        let hardware = self.runtime.cpu_hardware();
        let work = RegionWork::new(region);

        let plan = Plan {
            source: Some(Arc::clone(self.definition)),
            tiled: None,
            scratch: Box::new([]),
            physical: None,
            operation: terminal.operation_id(),
            attributes: terminal.operation.snapshot(),
            inputs: region.inputs().into(),
            outputs: outputs.into(),
            numerics: region.numerics(),
            failure: region.failure(),
            aliases: region.aliases().into(),
            kernel: KernelIdentity {
                name: "generated_native",
                version: "1.0.0",
            },
            kernel_index: 0,
            configuration: KernelConfiguration::OPAQUE,
            hardware_epoch: hardware.epoch(),
            worker_limit: clamped_worker_limit(self.runtime),
            cost: estimate_cost(CostInput::from_work(1, work.facts, false)),
            fallback: FallbackReason::Selected,
            extension: Extension::Native(Native {
                entry: Arc::new(entry),
                applicability,
                work_known: work.operations.is_some(),
            }),
        };

        self.definition.validate_generated(self.region, &plan)?;
        plan.into_executable(self.runtime)
    }
}

pub(crate) struct GeneratorDescriptor {
    pub(crate) spec: GeneratorSpec,
    pub(crate) generator: Box<dyn Generator>,
}

impl fmt::Debug for GeneratorDescriptor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Generator")
            .field(&self.spec)
            .finish()
    }
}

impl RuntimeBuilder {
    /// Registers a variant generator.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) for an empty identity, a duplicate within
    /// one provider, or a priority tie.
    pub fn register_generator<G: Generator>(
        &mut self,
        spec: GeneratorSpec,
        generator: G,
    ) -> Result<(), TensorError> {
        if spec.identity.name.is_empty()
            || spec.identity.version.is_empty()
            || spec.provider.version.is_empty()
        {
            return Err(TensorError::catalog("generator identity must be nonempty"));
        }

        if self.generators.iter().any(|entry| {
            (entry.spec.identity == spec.identity && entry.spec.provider == spec.provider)
                || entry.spec.priority == spec.priority
        }) {
            return Err(TensorError::catalog(
                "duplicate generator identity or priority tie",
            ));
        }

        self.generators.push(GeneratorDescriptor {
            spec,
            generator: Box::new(generator),
        });
        self.generators
            .sort_by_key(|entry| std::cmp::Reverse(entry.spec.priority));
        Ok(())
    }
}

impl Fusion {
    /// A generated executable must implement the whole definition for its request.
    pub(super) fn validate_generated(
        &self,
        region: Region<'_>,
        plan: &Plan,
    ) -> Result<(), TensorError> {
        self.validate_plan(region, plan)?;

        if matches!(plan.extension, Extension::Variants(_)) {
            return Err(TensorError::catalog(
                "a generated variant cannot be another compiled root",
            ));
        }

        Ok(())
    }
}

impl Plan {
    /// Whether this plan classifies its operands at execution instead of fixing them.
    #[inline]
    pub(crate) fn is_guarded(&self) -> bool {
        self.tiled.as_ref().is_some_and(|tiled| tiled.guarded)
            || matches!(self.extension, Extension::Native(_) | Extension::Device(_))
    }
}

#[cfg(test)]
mod tests;
