//! Explicit compilation of a checked definition into a guarded, data-free artifact.
mod apply;
pub(super) mod build;
mod device;
mod replay;
mod replay_device;
mod report;
pub(super) mod select;
mod shape;
pub(super) mod tiles;
mod tuning;
pub(super) mod variants;
pub(super) mod work;

pub(crate) use replay::VariantReplay;
pub use report::{
    Choice, CompileReport, DeclineReason, Declined, Explanation, MissReason, Operands, Producer,
    VariantKind, VariantReport,
};

#[cfg(test)]
pub(super) mod tests;

use std::sync::Arc;

#[cfg(doc)]
use crate::kernel::DispatchMode;
use crate::operation::TensorSpec;
use crate::plan::{
    Executable, Fusion,
    compile::build::{Requests, build},
    compile::variants::{Declines, finish},
};
use crate::{Runtime, TensorError};

/// Whether specialization is required, preferred or off.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum SpecializationPolicy {
    /// Build what the definition and target support; unsupported requests fall back.
    #[default]
    Preferred,
    /// Compilation fails with [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) unless at least one
    /// variant is built, including definitions that project no outputs.
    Required,
    /// Build no variant: every application runs the entire ordinary definition.
    Disabled,
}

/// Finite planning and retention bounds of one compilation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CompileLimits {
    /// Resident variants, including shape classes.
    pub variants: usize,
    /// Retained bytes of the whole artifact: root, definition, variants, shape table, code and
    /// report. Compilation fails with [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) when the
    /// mandatory root and definition exceed it, drops variants that do not fit, and omits decline
    /// records beyond it. An operation that owns unsized memory counts only its inline objects, so
    /// the figure is then a lower bound.
    pub bytes: usize,
    /// Shape-program table entries (at most 128 are evaluated).
    pub expressions: usize,
    /// Maximum registered generator visits per requested variant, in priority order.
    /// The first valid executable that fits the remaining count and bytes is retained.
    pub candidates: usize,
    /// Retained decline records.
    pub declined: usize,
    /// Smallest output element count any shape variant admits.
    pub min_elements: usize,
}

impl CompileLimits {
    /// Default bounded compilation and artifact-retention policy.
    pub const DEFAULT: Self = Self {
        variants: 4,
        bytes: 1024 * 1024,
        expressions: 128,
        candidates: 8,
        declined: 8,
        min_elements: 1024,
    };
}

impl Default for CompileLimits {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A checked static fact to specialize on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Specialization {
    /// Exactly these input layouts (dtype, device, shape, signed strides, offset).
    Exact(Box<[TensorSpec]>),
    /// Guarded runtime extents from the declared dimensions, with broadcasting.
    /// Actual inference and retained tile predicates must admit each invocation;
    /// a miss runs the complete ordinary definition, preserving its metadata errors.
    Shape,
}

/// Compilation policy, limits and requested specializations.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileOptions {
    policy: SpecializationPolicy,
    limits: CompileLimits,
    specializations: Vec<Specialization>,
}

impl CompileOptions {
    #[inline]
    /// Uses preferred specialization, default limits and inferred specialization requests.
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    /// Selects whether a compiled variant is preferred, required or disabled.
    pub fn policy(mut self, policy: SpecializationPolicy) -> Self {
        self.policy = policy;
        self
    }

    #[inline]
    #[must_use]
    /// Sets compilation-work and retained-artifact limits.
    pub fn limits(mut self, limits: CompileLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Adds one specialization. With none, an all-fixed definition specializes on its
    /// declared layouts and a definition with a runtime dimension on guarded shapes.
    #[inline]
    #[must_use]
    pub fn specialize(mut self, specialization: Specialization) -> Self {
        self.specializations.push(specialization);
        self
    }
}

impl Runtime {
    /// Compiles `fusion` into a reusable [`Executable`].
    ///
    /// Only metadata is consumed: no tensor kernel runs, no worker starts and no tensor is
    /// allocated. Equal compilations on this runtime return the same artifact while it
    /// stays resident.
    ///
    /// A definition that projects no outputs, or a forced kernel [`DispatchMode`], keeps
    /// ordinary source execution under [`SpecializationPolicy::Preferred`] and
    /// [`SpecializationPolicy::Disabled`]; forced dispatch also skips generators, and source
    /// application then honors the force request or returns its kernel selection error.
    /// [`SpecializationPolicy::Required`] rejects both because no whole-region variant is
    /// built.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) for a foreign definition, a definition
    /// without an operation, more explicit specializations than the variant limit, a definition
    /// above the byte limit, or an unmet [`SpecializationPolicy::Required`];
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution) for a definition with no input; the
    /// input errors of [`Fusion::apply`] for an inconsistent exact specification.
    pub fn compile(
        &self,
        fusion: &Fusion,
        options: CompileOptions,
    ) -> Result<Arc<Executable>, TensorError> {
        if !Arc::ptr_eq(&fusion.catalog, self.catalog()) {
            return Err(TensorError::catalog("fusion catalog mismatch"));
        }

        if fusion.inputs.is_empty() {
            return Err(TensorError::new(
                crate::ErrorKind::Execution,
                "compiled definitions require at least one input",
            ));
        }

        if fusion.nodes.is_empty() {
            return Err(TensorError::catalog(
                "a compiled definition needs an operation",
            ));
        }

        let CompileOptions {
            policy,
            limits,
            specializations,
        } = options;
        let resolved = Resolved {
            policy,
            limits,
            requests: resolve(fusion, specializations, limits)?,
        };

        let encode = compile_identity(self, fusion, &resolved);
        if let Some(cached) = self.cached_plan(&encode) {
            return Ok(cached);
        }

        let definition = Arc::new(fusion.clone());
        let built = if policy == SpecializationPolicy::Disabled
            || fusion.outputs.is_empty()
            || fusion.identity.is_none()
        {
            let reason = if policy == SpecializationPolicy::Disabled {
                DeclineReason::Disabled
            } else if fusion.outputs.is_empty() {
                DeclineReason::Ineligible
            } else {
                DeclineReason::Opaque
            };

            let mut declines = Declines::new(limits.declined);
            for kind in resolved
                .requests
                .exact
                .iter()
                .map(|_| VariantKind::Exact)
                .chain(resolved.requests.shape.then_some(VariantKind::Shape))
            {
                declines.push((kind, 0), reason);
            }

            crate::plan::compile::variants::Built {
                variants: Vec::new(),
                reports: Vec::new(),
                shape: None,
                declines,
            }
        } else {
            build(self, &definition, (&resolved.requests, limits))?
        };

        if policy == SpecializationPolicy::Required && built.variants.is_empty() {
            return Err(TensorError::catalog(
                "required specialization produced no variant",
            ));
        }

        let root = finish(self, &definition, (built, limits))?;
        self.cache_plan(&encode, &root);

        Ok(root)
    }
}

/// Explicit specializations validated against the declaration, or the derived default.
fn resolve(
    fusion: &Fusion,
    specializations: Vec<Specialization>,
    limits: CompileLimits,
) -> Result<Requests, TensorError> {
    if specializations.len() > limits.variants {
        return Err(TensorError::catalog(
            "more specializations than the variant limit",
        ));
    }

    let mut requests = Requests {
        exact: Vec::new(),
        shape: false,
    };

    for specialization in specializations {
        match specialization {
            Specialization::Shape => requests.shape = true,
            Specialization::Exact(specs) => {
                fusion.check_specs(&specs)?;
                if !requests.exact.contains(&specs) {
                    requests.exact.push(specs);
                }
            }
        }
    }

    if requests.exact.is_empty() && !requests.shape {
        let dynamic = fusion.inputs.iter().any(|input| {
            input
                .dimensions
                .iter()
                .flat_map(|axes| axes.iter())
                .any(|axis| matches!(axis, crate::plan::Dimension::Runtime(_)))
        });
        if dynamic {
            requests.shape = true;
        } else {
            requests.exact.push(
                fusion
                    .inputs
                    .iter()
                    .map(|input| input.spec.clone())
                    .collect(),
            );
        }
    }

    Ok(requests)
}

/// Canonical options after resolution.
pub(in crate::plan) struct Resolved {
    pub(in crate::plan) policy: SpecializationPolicy,
    pub(in crate::plan) limits: CompileLimits,
    pub(in crate::plan) requests: Requests,
}

/// Exact artifact identity: semantics, source permissions, numerics, target and options. It holds
/// no process-local id, address or hardware epoch; those expire through `is_current`.
pub(in crate::plan) fn compile_identity<'a>(
    runtime: &'a Runtime,
    fusion: &'a Fusion,
    resolved: &'a Resolved,
) -> impl Fn(&mut crate::plan::Identity<'_>) + 'a {
    move |identity| {
        let Some(source) = fusion.identity() else {
            identity.reject();
            return;
        };

        identity.word(4);
        identity.word(runtime.numerics().bits() as usize);
        identity.word(fusion.limits().rewrites);
        identity.word(fusion.limits().candidates);

        let features = runtime.catalog().cpu_features();
        for bit in [
            features.sse2(),
            features.avx2(),
            features.avx512f(),
            features.fma(),
        ] {
            identity.word(usize::from(bit));
        }

        identity.field(source.key().as_bytes());
        identity.word(resolved.policy as usize);

        let limits = resolved.limits;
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

        identity.word(resolved.requests.exact.len());
        for specs in &resolved.requests.exact {
            identity.word(specs.len());
            for spec in specs.iter() {
                identity.spec(spec.as_borrowed());
            }
        }

        identity.word(usize::from(resolved.requests.shape));
        identity.word(runtime.catalog().generators.len());
        for descriptor in runtime.catalog().generators.iter() {
            identity.field(descriptor.spec.identity.name.as_bytes());
            identity.field(descriptor.spec.identity.version.as_bytes());
            identity.word(i64::from(descriptor.spec.priority) as usize);
        }
    }
}
