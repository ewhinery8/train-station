//! Guard evaluation of compiled variants: the first admitting variant, every admitting
//! variant, or one named variant.
use std::cell::OnceCell;

use crate::plan::compile::device::analytical;
use crate::plan::compile::report::MissReason;
use crate::plan::compile::shape::Evaluation;
use crate::plan::compile::tiles::admits_binding;
use crate::plan::compile::variants::{Guard, VariantSet};
use crate::plan::region::{Binding, bind_nodes};
use crate::plan::{Plan, clamped_worker_limit};
use crate::{Layout, Runtime, Tensor, TensorSpec};

/// A variant whose guards admit the invocation, with its resolved output layout.
#[derive(Clone, Debug)]
pub(in crate::plan) struct Selected {
    pub(in crate::plan) index: usize,
    pub(in crate::plan) layout: Option<Layout>,
    pub(in crate::plan) gathered: usize,
    /// Schedule of a generated device variant: its position in the entry's configurations.
    /// Zero (the analytical default) for every other variant.
    pub(in crate::plan) ordinal: u8,
}

type Admitted = (Option<Layout>, usize);

/// The guard context of one invocation: CPU epochs, permissions and the shape
/// program's evaluation, computed once however many variants are checked.
struct Guards<'a> {
    set: &'a VariantSet,
    inputs: &'a [&'a Tensor],
    epoch: u64,
    limit: u32,
    preparation_epoch: u64,
    prepares: bool,
    evaluation: Option<Evaluation>,
    binding: OnceCell<Option<Binding>>,
}

impl<'a> Guards<'a> {
    fn new(set: &'a VariantSet, owner: &Runtime, inputs: &'a [&'a Tensor]) -> Self {
        Self {
            set,
            inputs,
            epoch: owner.cpu_hardware().epoch(),
            limit: clamped_worker_limit(owner),
            preparation_epoch: owner
                .cpu_executor()
                .client_preparation_epoch(owner.cpu_client()),
            prepares: owner.cpu_executor().client_prepares(owner.cpu_client()),
            evaluation: None,
            binding: OnceCell::new(),
        }
    }

    /// Guard order: shape relation, empty, minimum, gathered operands, exact layout,
    /// actual inference/tile domain, staleness.
    fn check(&mut self, index: usize) -> Result<Selected, MissReason> {
        let variant = &self.set.variants[index];
        let plan = &variant.executable.plan;
        let inputs = self.inputs;

        let outcome = match variant.guard {
            Guard::Exact => exact_guard(plan, inputs),
            Guard::Shape { floor, packed_only } => {
                let program = self
                    .set
                    .shape
                    .as_ref()
                    .expect("shape variants keep their program");

                let found = *self
                    .evaluation
                    .get_or_insert_with(|| program.evaluate(|input| inputs[input].shape()));

                let (layout, gathered) = shape_guard(
                    found,
                    (floor, packed_only),
                    (inputs, plan.tiled.as_ref().map(|tiled| tiled.gather_slots)),
                )?;
                let layout = layout.expect("a shape guard resolves the output layout");

                let binding = self.binding.get_or_init(|| {
                    let specs = inputs
                        .iter()
                        .map(|input| {
                            TensorSpec::new(
                                input.dtype().identity(),
                                input.layout().clone(),
                                input.device().identity(),
                            )
                        })
                        .collect();
                    bind_nodes(&self.set.definition, specs).ok()
                });

                let admitted = binding.as_ref().is_some_and(|binding| {
                    admits_binding(binding.region(&self.set.definition), (plan, &layout))
                });

                if !admitted {
                    return Err(MissReason::ShapeRelation);
                }

                Ok((Some(layout), gathered))
            }
        }
        .and_then(|(layout, gathered)| {
            // Only an entirely device-resident definition is independent of CPU policy.
            if self.set.cpu_independent
                || (plan.hardware_epoch == self.epoch
                    && plan.worker_limit == self.limit
                    && self.set.preparation_epoch == self.preparation_epoch
                    && (plan.physical.is_none() || self.prepares))
            {
                Ok((layout, gathered))
            } else {
                Err(MissReason::Stale)
            }
        });
        let (layout, gathered) = outcome?;
        analytical(
            self.set,
            Selected {
                index,
                layout,
                gathered,
                ordinal: 0,
            },
        )
        .ok_or(MissReason::Schedule)
    }
}

/// First variant, in selection order, whose guards admit the invocation. The reported
/// miss of an unselected invocation is that of the last variant considered.
pub(in crate::plan) fn select(
    set: &VariantSet,
    owner: &Runtime,
    inputs: &[&Tensor],
) -> Result<Selected, MissReason> {
    if set.variants.is_empty() {
        return Err(MissReason::NoVariant);
    }

    let mut guards = Guards::new(set, owner, inputs);
    let mut last = MissReason::NoVariant;
    for index in 0..set.variants.len() {
        match guards.check(index) {
            Ok(selected) => return Ok(selected),
            Err(reason) => last = reason,
        }
    }

    Err(last)
}

/// Every variant whose guards admit the invocation, in selection order. Nested worker
/// classes admit the same invocation, so more than one usually does. Tuning only.
pub(in crate::plan) fn admitting(
    set: &VariantSet,
    owner: &Runtime,
    inputs: &[&Tensor],
) -> Vec<Selected> {
    let mut guards = Guards::new(set, owner, inputs);
    (0..set.variants.len())
        .filter_map(|index| guards.check(index).ok())
        .collect()
}

/// One named variant's guards, evaluated exactly as selection would. A tuned variant is
/// only ever run through this check, so a record can never bypass a guard.
pub(in crate::plan) fn check(
    set: &VariantSet,
    index: usize,
    (owner, inputs): (&Runtime, &[&Tensor]),
) -> Result<Selected, MissReason> {
    if index >= set.variants.len() {
        return Err(MissReason::NoVariant);
    }
    Guards::new(set, owner, inputs).check(index)
}

fn exact_guard(plan: &Plan, inputs: &[&Tensor]) -> Result<Admitted, MissReason> {
    let gathered = plan
        .inputs
        .iter()
        .zip(inputs)
        .try_fold(0usize, |count, (spec, input)| {
            if input.layout() != &spec.layout {
                return Err(MissReason::Layout);
            }

            let gathered = plan.tiled.is_some()
                && (input.shape() != plan.outputs[0].shape() || !input.layout().is_contiguous());
            Ok(count + usize::from(gathered))
        })?;

    if plan
        .tiled
        .as_ref()
        .is_some_and(|tiled| gathered > tiled.gather_slots)
    {
        return Err(MissReason::Gathered);
    }

    Ok((None, gathered))
}

fn shape_guard(
    evaluation: Evaluation,
    (floor, packed_only): (usize, bool),
    (inputs, capacity): (&[&Tensor], Option<usize>),
) -> Result<Admitted, MissReason> {
    let Evaluation::Shape(extents) = evaluation else {
        return Err(MissReason::ShapeRelation);
    };

    let shape = extents.as_slice();
    let numel = shape
        .iter()
        .try_fold(1usize, |total, &extent| total.checked_mul(extent))
        .ok_or(MissReason::ShapeRelation)?;

    if numel == 0 {
        return Err(MissReason::Empty);
    }
    if numel < floor {
        return Err(MissReason::BelowMinimum);
    }

    let gathered = inputs
        .iter()
        .filter(|input| input.shape() != shape || !input.layout().is_contiguous())
        .count();

    if (packed_only && gathered > 0) || capacity.is_some_and(|capacity| gathered > capacity) {
        return Err(MissReason::Gathered);
    }

    let layout = Layout::from_shape(shape, 4).map_err(|_| MissReason::ShapeRelation)?;
    Ok((Some(layout), gathered))
}
