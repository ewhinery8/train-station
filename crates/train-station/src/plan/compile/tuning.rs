//! Tuned application of a compiled definition: the variants, and the complete source,
//! as candidates of one measured selection.
//!
//! The analytical choice is the first admitting variant. Tuning may prefer another
//! admitting variant (a different worker class admits the same invocation) or the
//! complete source definition. A record is only ever a preference: a preferred variant
//! runs through the same guard check as selection, so a guard miss keeps the analytical
//! choice. Residency is part of the key: a context whose retained pack is gone is
//! a different key, and the call is analytical until the pack exists again.
use std::sync::Arc;

use crate::consist::Consist;
use crate::error::TensorError;
use crate::execution::{TrialSubject, physical_residency};
use crate::kernel::{FallbackReason, MAX_PROPOSALS, SelectionKind};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::plan::compile::apply::{record, tracked};
use crate::plan::compile::device::{configuration, schedule, schedules};
use crate::plan::compile::replay::{VariantReplay, run_ordinary, run_variant};
use crate::plan::compile::report::{Producer, VariantKind};
use crate::plan::compile::select::{Selected, admitting, check, select};
use crate::plan::compile::variants::{Guard, VariantSet};
use crate::plan::compile::work::gate;
use crate::plan::{Executable, Identity, clamped_worker_limit};
use crate::runtime::{
    Barren, Candidate, Counter, Follow, Frame, KeyCache, Kind, MemoryDomain, Order, Proposed,
    Residency, Resolution, Runtime, Subject, TuningDecline,
};
use crate::tensor::Tensor;

/// What a compiled application runs: an admitted variant, or the complete original
/// definition as a guard miss would run it (no variant).
pub(in crate::plan) struct Run {
    pub(in crate::plan) variant: Option<Selected>,
}

impl Run {
    pub(in crate::plan) const fn variant(selected: Selected) -> Self {
        Self {
            variant: Some(selected),
        }
    }

    pub(in crate::plan) const fn source() -> Self {
        Self { variant: None }
    }
}

/// A compiled invocation as a tuning subject: the set's identity, its variant
/// geometry and the actual operands.
pub(crate) struct VariantCase<'a> {
    owner: &'a Runtime,
    root: &'a Executable,
    inputs: &'a [&'a Tensor],
    specs: Consist<TensorSpec<&'a Layout>>,
    /// Index of the first admitting variant: the analytical choice.
    first: usize,
    residency: Residency,
    worker_limit: u32,
    key: KeyCache,
}

impl<'a> VariantCase<'a> {
    fn new(
        root: &'a Executable,
        (owner, inputs): (&'a Runtime, &'a [&'a Tensor]),
        first: usize,
    ) -> Self {
        let set = root.plan.compiled().expect("a compiled artifact");
        let plan = &set.variants[first].executable.plan;

        let residency = if plan.physical.is_some() {
            let values: Consist<_> = inputs
                .iter()
                .map(|input| std::rc::Rc::clone(input.value()))
                .collect();
            Residency::of(physical_residency(owner, plan, values.as_ref()))
        } else {
            Residency::NotApplicable
        };

        Self {
            owner,
            root,
            inputs,
            specs: inputs
                .iter()
                .map(|input| {
                    TensorSpec::new(
                        input.dtype().identity(),
                        input.layout(),
                        input.device().identity(),
                    )
                })
                .collect(),
            first,
            residency,
            worker_limit: clamped_worker_limit(owner),
            key: KeyCache::new(),
        }
    }

    fn set(&self) -> &VariantSet {
        self.root.plan.compiled().expect("a compiled artifact")
    }

    /// Every schedule a generated device entry lists must be replayable on private
    /// outputs. Any other variant is replayable by construction of the compile.
    fn replayable(&self) -> bool {
        match &self.set().variants[self.first].executable.plan.extension {
            crate::plan::Extension::Device(device) => {
                let configurations = device.entry.configurations();
                !configurations.is_empty()
                    && configurations
                        .iter()
                        .all(|configuration| configuration.replay())
            }
            _ => true,
        }
    }

    /// The definition and the variant geometry: kind, floor, team and producer of every
    /// retained variant, so a recompiled set with other variants is another key.
    fn identify(&self, identity: &mut Identity<'_>) {
        let set = self.set();
        let key = set
            .definition
            .identity()
            .map_or(&[][..], |id| id.key().as_bytes());
        identity.field(key);
        identity.word(set.variants.len());

        for (variant, report) in set.variants.iter().zip(set.report.variants()) {
            identity.word(match variant.guard {
                Guard::Exact => 0,
                Guard::Shape { .. } => 1,
            });
            identity.word(match report.kind() {
                VariantKind::Exact => 0,
                VariantKind::Shape => 1,
            });
            identity.word(report.floor());
            identity.word(report.workers() as usize);

            match report.producer() {
                Producer::InterpretedTiles => identity.word(0),
                Producer::Lowering => identity.word(1),
                Producer::PhysicalLayout => identity.word(2),
                Producer::Structured => identity.word(4),
                Producer::Generator(generator) => {
                    identity.word(3);
                    identity.field(generator.name.as_bytes());
                    identity.field(generator.version.as_bytes());
                }
            }

            if let crate::plan::Extension::Device(device) = &variant.executable.plan.extension {
                // A changed device, driver or instruction-set target is another key.
                let [capability, driver] = device.entry.target_key();
                identity.field(&[capability.to_le_bytes(), driver.to_le_bytes()].concat());
                // The set of schedules a record may name is part of what it was measured on.
                identity.word(device.entry.configurations().len());
            }
        }
    }
}

impl Subject for VariantCase<'_> {
    #[inline]
    fn runtime(&self) -> &Runtime {
        self.owner
    }

    fn ineligible(&self, _: &Candidate) -> Option<TuningDecline> {
        let plan = &self.root.plan;

        if !self.owner.dispatch_mode().is_automatic() {
            Some(TuningDecline::ForcedDispatch)
        } else if !plan.numerics.is_strict() {
            Some(TuningDecline::Numerics)
        } else if !plan.failure.is_content_total() {
            Some(TuningDecline::NotReplayable)
        } else if self.set().definition.identity().is_none() {
            Some(TuningDecline::Unsupported)
        } else if !self.replayable() {
            Some(TuningDecline::NotReplayable)
        } else {
            None
        }
    }

    #[inline]
    fn residency(&self) -> Residency {
        self.residency
    }

    #[inline]
    fn key_cache(&self) -> &KeyCache {
        &self.key
    }

    fn encode(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Variants);
        self.identify(identity);
        identity.word(usize::from(self.root.plan.numerics.bits()));
        identity.word(self.specs.as_ref().len());

        for spec in self.specs.as_ref() {
            identity.geometry(*spec);
        }

        Frame {
            residency: self.residency,
            worker_limit: self.worker_limit,
            preferred_numa: self.owner.preferred_numa(),
        }
        .end(identity);
    }

    fn bucket(&self, identity: &mut Identity<'_>) {
        Frame::begin(identity, Kind::Variants);
        self.identify(identity);

        for spec in self.specs.as_ref() {
            identity.bucketed_geometry(*spec);
        }
        identity.word(self.worker_limit as usize);
    }

    fn proposals(&self, incumbent: Candidate) -> Result<Proposed, Barren> {
        let set = self.set();
        let mut candidates = vec![Candidate {
            kernel_index: self.first as u32,
            ordinal: 0,
            configuration: incumbent.configuration,
        }];
        candidates.push(Candidate {
            ordinal: 1,
            ..Candidate::SOURCE
        });

        let mut omitted = 0;
        for selected in admitting(set, self.owner, self.inputs) {
            // A device variant contributes every schedule its entry admits for this
            // extent (its default first, already the incumbent for the first variant);
            // any other variant contributes its own.
            for (_, configuration) in schedules(set, &selected) {
                if selected.index == self.first && configuration == incumbent.configuration {
                    continue;
                }

                if candidates.len() >= MAX_PROPOSALS {
                    omitted += 1;
                    continue;
                }

                candidates.push(Candidate {
                    kernel_index: selected.index as u32,
                    ordinal: candidates.len() as u8,
                    configuration,
                });
            }
        }

        Ok(Proposed {
            candidates,
            incumbent: 0,
            omitted,
            order: Order::Given,
        })
    }
}

impl Executable {
    /// Admits operands for explicit preparation: the definition's declared inputs for a
    /// compiled artifact, the frozen exact metadata for any other.
    pub(crate) fn admit_for_tuning(
        &self,
        owner: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        if self.plan.compiled().is_some() {
            self.admit(owner, inputs)
        } else {
            self.admit_operands(owner, inputs)
        }
    }

    /// Replays a compiled application on `inputs` and publishes only a tuning record.
    pub(crate) fn prepare_variants(
        self: &Arc<Self>,
        owner: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        let set = self.plan.compiled().expect("a compiled artifact");
        let tuning = owner.tuning();

        if tracked(inputs) {
            tuning.decline_preparation(TuningDecline::TrackedInputs);
            return Ok(());
        }

        let Ok(selected) = select(set, owner, inputs) else {
            tuning.decline_preparation(TuningDecline::NoCandidates);
            return Ok(());
        };
        let configuration = configuration(set, &selected);
        let incumbent = Candidate::incumbent(selected.index as u32, configuration);
        let case = VariantCase::new(self, (owner, inputs), selected.index);
        let subject =
            TrialSubject::Variants(VariantReplay::new(self, (owner, inputs), (&[], &selected)));

        tuning.prepare(&case, (incumbent, &subject));

        Ok(())
    }

    /// The exact tuning key of a compiled application on `inputs`. Test builds only.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn variant_key(
        self: &Arc<Self>,
        owner: &Runtime,
        inputs: &[&Tensor],
    ) -> Option<(u64, Box<[u8]>)> {
        let set = self.plan.compiled()?;
        let selected = select(set, owner, inputs).ok()?;
        let case = VariantCase::new(self, (owner, inputs), selected.index);
        let subject: &dyn Subject = &case;
        subject.owned()
    }

    /// Compiled application with tuning enabled: the table may prefer another admitting
    /// variant or the complete source; a trial step may follow publication.
    pub(in crate::plan) fn apply_tuned(
        self: &Arc<Self>,
        (owner, inputs): (&Runtime, &[&Tensor]),
        selected: Selected,
    ) -> Result<Vec<Tensor>, TensorError> {
        let set = self.plan.compiled().expect("a compiled artifact");
        let tuning = owner.tuning();

        let (run, resolution) = match tuning.gate(gate(set, &selected)) {
            Err(kind) => (Run::variant(selected), Resolution::plain(kind)),
            Ok(()) => self.tuned_run((owner, inputs), selected),
        };

        let (selection, mut follow) = (resolution.selection, resolution.follow);

        if matches!(follow, Follow::Sample(_)) && device_resident(inputs) {
            // A host span of a device call times the launch, not the work, and fencing
            // every sampled call would add a host synchronization to production. Device
            // records age by key change (device, driver, resources) and cooldown instead.
            follow = Follow::Nothing;
        }

        let sampled = matches!(follow, Follow::Sample(_)).then(|| tuning.now());
        let reference_binding = (!matches!(follow, Follow::Nothing)).then(|| match &run.variant {
            Some(selected) => selected.clone(),
            None => select(set, owner, inputs).expect("tuning selected an admitted variant"),
        });

        // A compiled application is one subject: what runs inside it is not tuned as
        // another, so a variant session and a tiled session never stack on one call.
        let outputs = tuning.contained(|| match run.variant {
            Some(selected) => run_variant((owner, set), inputs, selected),
            None => {
                record(owner, self, (FallbackReason::Selected, selection));
                run_ordinary(set, owner, inputs)
            }
        })?;

        let span = sampled.map(|started| tuning.now().saturating_sub(started));

        if let Some(selected) = reference_binding {
            let subject = TrialSubject::Variants(VariantReplay::new(
                self,
                (owner, inputs),
                (&outputs, &selected),
            ));
            tuning.after_publication((follow, span), &subject);
        }

        Ok(outputs)
    }

    /// What the table prefers for this invocation, with every guard re-checked.
    fn tuned_run(
        self: &Arc<Self>,
        (owner, inputs): (&Runtime, &[&Tensor]),
        selected: Selected,
    ) -> (Run, Resolution) {
        let set = self.plan.compiled().expect("a compiled artifact");
        let tuning = owner.tuning();
        let configuration = configuration(set, &selected);
        let incumbent = Candidate::incumbent(selected.index as u32, configuration);
        let case = VariantCase::new(self, (owner, inputs), selected.index);
        let resolution = tuning.resolve_eligible(&case, incumbent);

        match resolution.winner {
            None => (Run::variant(selected), resolution),
            Some(winner) if winner.is_source() => (Run::source(), resolution),
            Some(winner) if winner.kernel_index as usize == selected.index => {
                match schedule(set, selected.clone(), &winner.configuration) {
                    Some(scheduled) => (Run::variant(scheduled), resolution),
                    None => unlisted(owner, selected),
                }
            }
            Some(winner) => {
                let admitted = check(set, winner.kernel_index as usize, (owner, inputs))
                    .ok()
                    .and_then(|admitted| schedule(set, admitted, &winner.configuration));
                match admitted {
                    Some(admitted) => (Run::variant(admitted), resolution),
                    None => unlisted(owner, selected),
                }
            }
        }
    }

    /// What `apply` would run, with the table's preference and its payback, and
    /// without counting a hit or starting a session.
    pub(in crate::plan) fn tuned_view(
        self: &Arc<Self>,
        (owner, inputs): (&Runtime, &[&Tensor]),
        selected: Selected,
    ) -> (Run, SelectionKind, Option<u64>) {
        let set = self.plan.compiled().expect("a compiled artifact");
        let tuning = owner.tuning();

        if let Err(kind) = tuning.gate(gate(set, &selected)) {
            return (Run::variant(selected), kind, None);
        }

        let configuration = configuration(set, &selected);
        let incumbent = Candidate::incumbent(selected.index as u32, configuration);
        let case = VariantCase::new(self, (owner, inputs), selected.index);

        if case.ineligible(&incumbent).is_some() {
            return (Run::variant(selected), SelectionKind::Analytical, None);
        }

        let peek = tuning.peek(&case);
        let run = match peek.winner {
            Some(winner) if winner.is_source() => Run::source(),
            Some(winner) => check(set, winner.kernel_index as usize, (owner, inputs))
                .ok()
                .and_then(|admitted| schedule(set, admitted, &winner.configuration))
                .map_or_else(|| Run::variant(selected), Run::variant),
            None => Run::variant(selected),
        };

        (run, peek.selection, peek.break_even)
    }
}

/// A record names a schedule the code no longer lists or admits: counted, and the call
/// takes the analytical variant.
fn unlisted(owner: &Runtime, selected: Selected) -> (Run, Resolution) {
    owner.tuning().counters().bump(Counter::Unlisted);
    (
        Run::variant(selected),
        Resolution::plain(SelectionKind::Analytical),
    )
}

/// Whether the application's operands live outside host memory.
fn device_resident(inputs: &[&Tensor]) -> bool {
    inputs
        .iter()
        .any(|input| input.device().memory_domain() != MemoryDomain::Host)
}
