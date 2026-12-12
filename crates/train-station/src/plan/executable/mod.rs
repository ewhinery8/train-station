//! The owning [`Executable`] artifact of a compiled plan and its bind-and-run entry.
use std::any::Any;
use std::fmt;
use std::sync::Arc;

use crate::error::{ErrorKind, TensorError};
use crate::kernel::SelectedSchedule;
use crate::plan::Plan;
use crate::runtime::{Catalog, Runtime};
use crate::tensor::Tensor;

/// Owning operation or compiled-region artifact, with no live tensors or buffers.
///
/// It holds the runtime's catalog, which keeps the selected kernel and provider resources
/// alive. Create one with [`Runtime::compile`] or [`Plan::into_executable`].
pub struct Executable {
    pub(crate) plan: Plan,
    pub(crate) catalog: Arc<Catalog>,
}

impl Executable {
    #[inline]
    /// Immutable metadata and preferred schedule owned by this artifact.
    pub const fn plan(&self) -> &Plan {
        &self.plan
    }

    #[inline]
    pub(crate) fn is_current(&self, runtime: &Runtime) -> bool {
        if let Some(set) = self.plan.compiled() {
            if set.cpu_independent {
                return true;
            }
            if set.preparation_epoch
                != runtime
                    .cpu_executor()
                    .client_preparation_epoch(runtime.cpu_client())
            {
                return false;
            }
        }

        self.plan.hardware_epoch == runtime.cpu_hardware().epoch()
            && self.plan.worker_limit
                == runtime
                    .cpu_executor()
                    .client_worker_limit(runtime.cpu_client())
                    .max(1) as u32
            && (self.plan.physical.is_none()
                || runtime.cpu_executor().client_prepares(runtime.cpu_client()))
    }

    #[inline]
    pub(crate) fn attributes(&self) -> &(dyn Any + Send + Sync) {
        self.plan.attributes.as_any()
    }

    #[inline]
    pub(crate) fn selection(&self) -> SelectedSchedule<'_> {
        SelectedSchedule {
            kernel: &self.catalog.kernels()[self.plan.kernel_index],
            kernel_index: self.plan.kernel_index as u32,
            configuration: self.plan.configuration,
            cost: self.plan.cost,
            fallback: self.plan.fallback,
        }
    }

    /// Binds fresh operands and returns the outputs in declared order.
    ///
    /// `runtime` must share this artifact's catalog, and every operand must have the dtype,
    /// layout and device the artifact was planned for. Admission and helpers follow the
    /// invoking client's current policy, and gradients use ordinary operation rules. A
    /// physical-layout schedule falls back to its source operations when CPU preparation is
    /// disabled or its hardware or worker assumptions have expired; those execute in
    /// insertion order before returning, while other outputs follow the forward deferral
    /// policy. Binding errors occur before any operand is evaluated.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if the catalog or input count differs;
    /// [`ErrorKind::Execution`] if an operand belongs to a different runtime;
    /// [`ErrorKind::Layout`] if an operand's metadata differs from the planned one;
    /// [`ErrorKind::Gradient`] if a tracked operand has no derivative rule. For a compiled
    /// artifact, as [`Self::apply`].
    pub fn run(
        self: &Arc<Self>,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if self.plan.compiled().is_some() {
            return self.apply_in(runtime, inputs);
        }
        self.admit_operands(runtime, inputs)?;
        self.run_bound(runtime, inputs)
    }

    /// Checks catalog, arity, owner and exact input metadata before any operand is
    /// evaluated.
    pub(crate) fn admit_operands(
        &self,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<(), TensorError> {
        if !Arc::ptr_eq(runtime.catalog(), &self.catalog) || inputs.len() != self.plan.inputs.len()
        {
            return Err(TensorError::catalog(
                "executable catalog or input arity mismatch",
            ));
        }

        for (input, expected) in inputs.iter().zip(self.plan.inputs.iter()) {
            if !runtime.same_owner(input.value().runtime()) {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "executable operands use a different runtime; create them inside the runtime's `enter(|| ...)` call",
                ));
            }

            if input.dtype().identity() != expected.dtype
                || input.layout() != &expected.layout
                || input.device().identity() != expected.device
            {
                return Err(TensorError::new(
                    ErrorKind::Layout,
                    "executable input metadata mismatch",
                ));
            }
        }

        Ok(())
    }

    /// Execution after owner, arity and exact input metadata were admitted.
    fn run_bound(
        self: &Arc<Self>,
        runtime: &Runtime,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if self.plan.physical.is_some() && !self.is_current(runtime) {
            return runtime.without_fusion(|| {
                self.plan
                    .fusion()
                    .expect("physical source")
                    .apply_unfused(runtime, inputs)
            });
        }

        if let Some(source) = self.plan.fusion()
            && crate::gradtrack::is_highball()
            && inputs.iter().any(|input| input.track().is_some())
        {
            return runtime.without_fusion(|| {
                if self.plan.physical.is_some() {
                    source.apply_unfused(runtime, inputs)
                } else {
                    source.defer_source(runtime, inputs)
                }
            });
        }

        if self.plan.physical.is_some() {
            if inputs.iter().any(|input| !input.value().is_ready()) {
                return runtime.without_fusion(|| {
                    self.plan
                        .fusion()
                        .expect("physical source")
                        .apply_unfused(runtime, inputs)
                });
            }

            return crate::execution::bind_executable(self, runtime, inputs)
                .into_iter()
                .map(|value| Tensor::from_value(value).finish_immediate())
                .collect();
        }

        let descriptor = self
            .catalog
            .operation(self.plan.operation)
            .expect("validated operation");

        let recording =
            crate::gradtrack::is_highball() && inputs.iter().any(|input| input.track().is_some());

        if recording
            && descriptor
                .differentiation()
                .is_none_or(|rule| rule.edges.len() < inputs.len())
        {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "executable has no derivative for requested inputs",
            ));
        }

        let values = crate::execution::bind_executable(self, runtime, inputs);
        if recording {
            for value in values.as_ref() {
                if let Some(execution) = value.execution() {
                    execution.mark_tracked();
                }
            }
        }

        let mut outputs: Vec<_> = values.into_iter().map(Tensor::from_value).collect();

        if let Some(rule) = descriptor.differentiation() {
            crate::gradtrack::record_operation(
                (rule, self.plan.attributes.clone().into_saved()),
                inputs,
                &mut outputs,
            );
        }

        outputs.into_iter().map(Tensor::finish_immediate).collect()
    }
}

impl fmt::Debug for Executable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Executable")
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Executable>();
};

#[cfg(test)]
mod tests;
