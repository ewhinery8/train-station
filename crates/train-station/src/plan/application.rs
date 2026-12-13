//! Fresh metadata binding and immediate ordered application of explicit definitions.
use std::sync::Arc;

#[cfg(doc)]
use crate::ErrorKind;

use crate::dtype::DtypeIdentity;
use crate::operation::TensorSpec;
use crate::plan::{
    Dimension,
    definition::{Fusion, InputDeclaration},
    region::bind_nodes,
};
use crate::runtime::DeviceIdentity;
use crate::tensor::Layout;
use crate::{Runtime, Tensor, TensorError};
impl Fusion {
    /// Applies the definition to `inputs` and returns its outputs in declared order.
    ///
    /// Metadata is bound before any effect, and a pure supported call may use one registered
    /// lowering. Tracked calls always record the complete source composition. Every source
    /// node completes in insertion order, and no outputs escape a failed application.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if `runtime` is not this definition's runtime, the input count
    /// differs, or an input's dtype or device differs from its declaration;
    /// [`ErrorKind::Execution`] if an input belongs to a different runtime;
    /// [`ErrorKind::Shape`] or [`ErrorKind::Layout`] if an input violates its declared
    /// dimensions or layout. Failures of the operations themselves are also returned.
    pub fn apply(&self, runtime: &Runtime, inputs: &[&Tensor]) -> Result<Vec<Tensor>, TensorError> {
        self.check_inputs(runtime, inputs)?;
        self.apply_admitted(runtime, inputs)
    }

    /// [`Self::apply`] after the caller already admitted `inputs` with `check_inputs`.
    pub(super) fn apply_admitted(
        &self,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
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
        let binding = bind_nodes(self, specs)?;

        let tracked =
            crate::gradtrack::is_highball() && inputs.iter().any(|input| input.track().is_some());

        if tracked {
            binding.check_derivatives(self, inputs)?;
        }

        let region = binding.region(self);

        let encode = |identity: &mut super::Identity<'_>| {
            let Some(source) = &self.identity else {
                identity.reject();
                return;
            };
            identity.word(2);
            identity.field(super::layout::FORMAT);
            identity.word(self.limits.rewrites);
            identity.word(self.limits.candidates);
            identity.field(source.key().as_bytes());
            identity.word(region.specs().len());
            for spec in region.specs() {
                identity.spec(spec.as_borrowed());
            }
            identity.word(region.saves().len());
            for save in region.saves() {
                identity.word(save.slot.index());
                identity.word(save.kind as usize);
            }
        };

        let cached = if !tracked {
            runtime.cached_plan(&encode)
        } else {
            None
        };

        let artifact = if tracked {
            None
        } else if cached.is_some() {
            cached
        } else {
            match self.make_up(runtime, region)? {
                Some(plan) => Some(plan),
                None => match super::reduction::compile_structured(runtime, region)? {
                    Some(plan) => Some(plan),
                    None => super::layout::compile_physical(runtime, region)?,
                },
            }
            .map(|plan| plan.into_executable(runtime))
            .transpose()?
            .inspect(|artifact| {
                runtime.cache_plan(&encode, artifact);
            })
        };

        if let Some(artifact) = artifact {
            let outputs = artifact.run(runtime, inputs)?;
            for output in &outputs {
                output.eval()?;
            }
            return Ok(outputs);
        }

        self.expand_with((runtime, inputs, region.uses()), |output| {
            output.eval().map(|_| ())
        })
    }

    /// Applies the definition as its plain source operations, without any replacement.
    ///
    /// Intermediates are retired after their last observed consumer; projected outputs and
    /// independently owned saves stay live.
    ///
    /// # Errors
    ///
    /// As [`Self::apply`].
    pub fn apply_unfused(
        &self,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        self.source_with((runtime, inputs), |output| output.eval().map(|_| ()))
    }

    /// Rebuilds the ancestor-only automatic source with ordinary deferred AD.
    /// Explicit definitions retain their insertion-order eager application.
    pub(super) fn defer_source(
        &self,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        self.source_with((runtime, inputs), |_| Ok(()))
    }

    fn source_with(
        &self,
        (runtime, inputs): (&Runtime, &[&Tensor]),
        observe: impl FnMut(&Tensor) -> Result<(), TensorError>,
    ) -> Result<Vec<Tensor>, TensorError> {
        self.check_inputs(runtime, inputs)?;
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
        let binding = bind_nodes(self, specs)?;

        if crate::gradtrack::is_highball() && inputs.iter().any(|input| input.track().is_some()) {
            binding.check_derivatives(self, inputs)?;
        }

        self.expand_with((runtime, inputs, binding.region(self).uses()), observe)
    }

    fn expand_with(
        &self,
        (runtime, inputs, uses): (&Runtime, &[&Tensor], &[usize]),
        mut observe: impl FnMut(&Tensor) -> Result<(), TensorError>,
    ) -> Result<Vec<Tensor>, TensorError> {
        let mut remaining = uses.to_vec();
        let mut values = Vec::with_capacity(uses.len());
        values.extend(
            inputs
                .iter()
                .enumerate()
                .map(|(slot, input)| (remaining[slot] != 0).then(|| (*input).clone())),
        );

        for node in &self.nodes {
            let operands: Vec<_> = node
                .inputs
                .iter()
                .map(|slot| values[slot.index].as_ref().expect("live source operand"))
                .collect();
            let outputs = node.operation.apply(&operands, runtime)?;

            if outputs.len() != node.outputs.len() {
                return Err(TensorError::catalog(
                    "typed output conversion changed arity",
                ));
            }

            for output in &outputs {
                observe(output)?;
            }

            // Observation completes before retirement. Views, AD saves and deferred
            // readers own their references independently of this source slot table.
            for input in &node.inputs {
                remaining[input.index] -= 1;
                if remaining[input.index] == 0 {
                    values[input.index] = None;
                }
            }

            values.extend(
                outputs
                    .into_iter()
                    .zip(&node.outputs)
                    .map(|(output, slot)| (remaining[slot.index] != 0).then_some(output)),
            );
        }

        Ok(self
            .outputs
            .iter()
            .map(|slot| {
                values[slot.index]
                    .as_ref()
                    .expect("pinned source output")
                    .clone()
            })
            .collect())
    }

    /// Owner, arity, representation and declared-dimension admission. Every failure
    /// is an invalid caller input: it precedes any specialization decision.
    pub(super) fn check_inputs(
        &self,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        if !Arc::ptr_eq(&self.catalog, runtime.catalog()) || inputs.len() != self.inputs.len() {
            return Err(TensorError::catalog(
                "fusion catalog or input arity mismatch",
            ));
        }

        let mut labels = Labels::new();
        for (input, declared) in inputs.iter().zip(&self.inputs) {
            if !runtime.same_owner(input.value().runtime()) {
                return Err(crate::TensorError::new(
                    crate::ErrorKind::Execution,
                    "fusion input owner mismatch",
                ));
            }

            declared.check(
                (
                    input.dtype().identity(),
                    input.device().identity(),
                    input.layout(),
                ),
                &mut labels,
            )?;
        }

        Ok(())
    }

    /// The same admission applied to representation-only specifications.
    pub(super) fn check_specs(&self, specs: &[TensorSpec]) -> Result<(), TensorError> {
        if specs.len() != self.inputs.len() {
            return Err(TensorError::catalog(
                "fusion catalog or input arity mismatch",
            ));
        }

        let mut labels = Labels::new();
        for (spec, declared) in specs.iter().zip(&self.inputs) {
            declared.check((spec.dtype, spec.device, &spec.layout), &mut labels)?;
        }

        Ok(())
    }
}

impl InputDeclaration {
    fn check(
        &self,
        (dtype, device, layout): (DtypeIdentity, DeviceIdentity, &Layout),
        labels: &mut Labels,
    ) -> Result<(), TensorError> {
        if dtype != self.spec.dtype || device != self.spec.device {
            return Err(TensorError::catalog(
                "fusion input dtype or device mismatch",
            ));
        }

        let Some(axes) = &self.dimensions else {
            return if layout == &self.spec.layout {
                Ok(())
            } else {
                Err(TensorError::new(
                    crate::ErrorKind::Layout,
                    "fixed fusion input layout mismatch",
                ))
            };
        };

        if axes.len() != layout.rank() {
            return Err(TensorError::new(
                crate::ErrorKind::Shape,
                "fusion input rank mismatch",
            ));
        }

        for (axis, &extent) in axes.iter().zip(layout.shape()) {
            match *axis {
                Dimension::Fixed(expected) if expected != extent => {
                    return Err(TensorError::new(
                        crate::ErrorKind::Shape,
                        "fixed fusion dimension mismatch",
                    ));
                }
                Dimension::Runtime(label) if !labels.bind(label, extent) => {
                    return Err(TensorError::new(
                        crate::ErrorKind::Shape,
                        "shared runtime dimension mismatch",
                    ));
                }
                _ => {}
            }
        }

        Ok(())
    }
}

/// Runtime-label equality table. The common few labels live inline, with no allocation.
pub(super) struct Labels {
    inline: [(u32, usize); 16],
    len: usize,
    spill: Vec<(u32, usize)>,
}

impl Labels {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            inline: [(0, 0); 16],
            len: 0,
            spill: Vec::new(),
        }
    }

    /// False when the label was already bound to a different extent.
    #[inline]
    pub(super) fn bind(&mut self, label: u32, extent: usize) -> bool {
        for entry in self.inline[..self.len].iter().chain(&self.spill) {
            if entry.0 == label {
                return entry.1 == extent;
            }
        }

        if self.len < self.inline.len() {
            self.inline[self.len] = (label, extent);
            self.len += 1;
        } else {
            self.spill.push((label, extent));
        }

        true
    }
}
