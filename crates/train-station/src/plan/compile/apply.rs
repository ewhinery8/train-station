//! Compiled application: owner admission, guard selection, execution and inspection.
use std::sync::Arc;

use crate::gradtrack::{dark_territory, is_highball};
use crate::kernel::{
    FallbackReason, KernelConfiguration, KernelIdentity, SelectedPath, SelectionKind,
};
use crate::plan::compile::device::configuration;
use crate::plan::compile::replay::run_variant;
use crate::plan::compile::report::{Choice, Explanation, MissReason, Operands};
use crate::plan::compile::select::select;
use crate::plan::compile::tuning::Run;
use crate::plan::compile::variants::VariantSet;
use crate::plan::compile::work::{Work, bound, operands};
use crate::plan::training::prepare;
use crate::plan::{CompileReport, Executable, Extension};
use crate::{ErrorKind, PackingChoice, Runtime, Tensor, TensorError};

impl Executable {
    /// Retained variants and bounded decline records; `None` for a non-compiled artifact.
    #[inline]
    pub fn report(&self) -> Option<&CompileReport> {
        self.plan.compiled().map(|set| &set.report)
    }

    /// Applies the definition to fresh inputs on their owner. A non-compiled artifact
    /// delegates to [`Self::run`]. Supported F32 Add/Mul/Sum training records a reusable
    /// compositional derivative schedule; other tracked inputs expand the original
    /// definition. A guard miss runs the entire
    /// ordinary definition, and otherwise one variant executes; once it starts, its
    /// failure propagates and nothing reruns.
    ///
    /// # Errors
    /// [`ErrorKind::Execution`] for no input or inputs of different owners;
    /// [`ErrorKind::Catalog`] for a foreign catalog, arity, dtype or device mismatch;
    /// [`ErrorKind::Shape`] or [`ErrorKind::Layout`] for a violated declaration; any
    /// execution failure of the selected path.
    pub fn apply(self: &Arc<Self>, inputs: &[&Tensor]) -> Result<Vec<Tensor>, TensorError> {
        self.apply_in(owner_of(inputs)?, inputs)
    }

    /// Describes what [`Self::apply`] would choose without executing tensor kernels.
    /// A supported tracked call may bind and cache training metadata.
    ///
    /// This inspection entry point remains supported in 0.4. The detailed fields
    /// exposed by [`Explanation`] are preview and may change with step-level planning.
    ///
    /// # Errors
    /// The input errors of [`Self::apply`]; [`ErrorKind::Catalog`] for a non-compiled artifact.
    pub fn explain(self: &Arc<Self>, inputs: &[&Tensor]) -> Result<Explanation, TensorError> {
        let owner = owner_of(inputs)?;
        let set = self
            .plan
            .compiled()
            .ok_or_else(|| TensorError::catalog("executable is not a compiled definition"))?;
        self.admit(owner, inputs)?;

        let disabled = owner.tuning_policy().mode() == crate::TuningMode::Disabled;
        let plain = if disabled {
            SelectionKind::Disabled
        } else {
            SelectionKind::Analytical
        };

        if tracked(inputs) {
            if let Some(artifact) = prepare(self, owner, inputs)? {
                let mut explanation = dark_territory(|| artifact.explain(inputs))?;
                explanation.choice = Choice::Training;
                return Ok(explanation);
            }
            return Ok(Explanation::fallback(Choice::TrackedExpansion, None, plain));
        }

        let selected = match select(set, owner, inputs) {
            Ok(selected) => selected,
            Err(reason) => {
                return Ok(Explanation::fallback(Choice::Fallback, Some(reason), plain));
            }
        };

        let (run, selection, break_even) = if disabled {
            (Run::variant(selected), plain, None)
        } else {
            self.tuned_view((owner, inputs), selected)
        };

        let Some(selected) = run.variant else {
            let mut explanation = Explanation::fallback(Choice::Fallback, None, selection);
            explanation.break_even = break_even;
            return Ok(explanation);
        };

        let variant = &set.variants[selected.index].executable;
        let layout = selected
            .layout
            .as_ref()
            .unwrap_or(&variant.plan.outputs[0].layout);
        let work = bound(set, &selected);
        let configuration = configuration(set, &selected);

        Ok(Explanation {
            choice: Choice::Variant(selected.index),
            miss: None,
            workers: variant
                .plan
                .physical
                .as_ref()
                .map_or(configuration.workers(), |schedule| {
                    schedule
                        .nodes
                        .iter()
                        .map(|node| node.configuration.workers())
                        .max()
                        .unwrap_or(1)
                }),
            tile_elements: configuration.tile_n(),
            packing: configuration.packing(),
            operands: operands(&variant.plan, inputs, layout),
            configuration: Some(configuration),
            ordinal: Some(selected.ordinal),
            work,
            selection,
            break_even,
        })
    }

    /// Shared body of `apply` and `run` on a compiled root, bound to a known owner.
    pub(in crate::plan) fn apply_in(
        self: &Arc<Self>,
        owner: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let Some(set) = self.plan.compiled() else {
            return self.run(owner, inputs);
        };

        self.admit(owner, inputs)?;
        let plain = owner.tuning().plain_selection();

        if tracked(inputs) {
            if let Some(artifact) = prepare(self, owner, inputs)? {
                let mut outputs = dark_territory(|| artifact.apply_in(owner, inputs))?;
                crate::plan::training::record(&artifact, inputs, &mut outputs);
                return Ok(outputs);
            }
            record(owner, self, (FallbackReason::TrackedExpansion, plain));
            return set.definition.apply_admitted(owner, inputs);
        }

        let Ok(selected) = select(set, owner, inputs) else {
            record(owner, self, (FallbackReason::GuardMiss, plain));
            return set.definition.apply_admitted(owner, inputs);
        };

        if owner.tuning().enabled() {
            return self.apply_tuned((owner, inputs), selected);
        }

        run_variant((owner, set), inputs, selected)
    }

    /// Invalid caller inputs fail here, before any specialization decision.
    pub(in crate::plan) fn admit(
        &self,
        owner: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        let set = self.plan.compiled().expect("a compiled artifact");

        if !Arc::ptr_eq(owner.catalog(), &self.catalog) {
            return Err(TensorError::catalog(
                "compiled artifact and inputs use different catalogs",
            ));
        }

        set.definition.check_inputs(owner, inputs)
    }
}

impl Explanation {
    pub(in crate::plan) fn fallback(
        choice: Choice,
        miss: Option<MissReason>,
        selection: SelectionKind,
    ) -> Self {
        Self {
            choice,
            miss,
            workers: 0,
            tile_elements: 0,
            packing: PackingChoice::Direct,
            operands: Operands::None,
            selection,
            break_even: None,
            configuration: None,
            ordinal: None,
            work: Work::NONE,
        }
    }
}

fn owner_of<'a>(inputs: &[&'a Tensor]) -> Result<&'a Runtime, TensorError> {
    inputs
        .first()
        .map(|input| input.value().runtime())
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Execution,
                "compiled application requires at least one input",
            )
        })
}

#[inline]
pub(in crate::plan) fn tracked(inputs: &[&Tensor]) -> bool {
    is_highball() && inputs.iter().any(|input| input.track().is_some())
}

/// Lazy trace entry: constructed only when dispatch tracing is enabled.
pub(in crate::plan) fn record(
    owner: &Runtime,
    root: &Executable,
    (reason, selection): (FallbackReason, SelectionKind),
) {
    owner.record_selected_path(|| {
        SelectedPath::capture(
            KernelIdentity {
                name: "compiled_apply",
                version: "1.0.0",
            },
            KernelConfiguration::OPAQUE,
            (1, root.plan.cost, reason),
        )
        .with_selection(selection)
    });
}

impl crate::plan::Plan {
    #[inline]
    pub(crate) fn compiled(&self) -> Option<&VariantSet> {
        match &self.extension {
            Extension::Variants(set) => Some(set),
            _ => None,
        }
    }
}
