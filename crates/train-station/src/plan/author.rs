//! Metadata-only authoring of a single-operation schedule.
use std::sync::Arc;

use crate::kernel::{ConfigurationQuery, KernelSignature, select_kernel};
use crate::operation::{
    InvocationAttributes, Operation, TensorSpec, check_registered_inputs, resolve_outputs,
};
use crate::plan::{Executable, Plan, clamped_worker_limit};
use crate::{Runtime, TensorError};

impl Plan {
    /// Plans a single registered operation over `inputs` without evaluating tensors.
    ///
    /// Representation, domain, inference, output and kernel checks all run here.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the operation is not installed, has
    /// effects or non-replayable attributes, or infers no output. Any error from input validation,
    /// [`Operation::infer`] or kernel selection is also returned.
    ///
    /// # Safety
    ///
    /// Attributes must already be resolved and replayable for every binding of the returned
    /// plan. Omitting [`Operation::discover`] must be semantically inert, preserving its
    /// validation, effects and failure contract. A key alone does not establish this
    /// property.
    pub unsafe fn operation_for<O: Operation>(
        runtime: &Runtime,
        operation: O,
        inputs: &[TensorSpec],
    ) -> Result<Self, TensorError> {
        let catalog = runtime.catalog();
        let descriptor = catalog
            .operation_for::<O>()
            .ok_or_else(|| TensorError::catalog("plan operation is not installed"))?;

        for input in inputs {
            super::region::validate_spec(catalog, input)?;
        }

        let specs: Vec<_> = inputs.iter().map(TensorSpec::as_borrowed).collect();
        check_registered_inputs(catalog, descriptor, &specs)?;

        if !descriptor.effects().is_pure() || O::key(operation.attributes()).is_none() {
            return Err(TensorError::catalog(
                "plan requires pure replayable attributes",
            ));
        }

        let inferred = O::infer(operation.attributes(), &specs)?;

        if inferred.is_empty() {
            return Err(TensorError::catalog(
                "metadata-authored plans require an observable output",
            ));
        }

        if inferred.len() != descriptor.aliases().len() {
            return Err(TensorError::catalog("plan output arity mismatch"));
        }

        let outputs = resolve_outputs(catalog, inferred, (&specs, descriptor.aliases()))?;
        let output_specs: Vec<_> = outputs
            .as_ref()
            .iter()
            .map(|output| {
                TensorSpec::new(
                    catalog
                        .dtype(output.dtype)
                        .expect("checked dtype")
                        .identity(),
                    &output.layout,
                    output.device.identity(),
                )
            })
            .collect();

        let hardware = runtime.cpu_hardware();
        let worker_limit = clamped_worker_limit(runtime);

        let query = ConfigurationQuery::new(
            KernelSignature {
                inputs: &specs,
                outputs: &output_specs,
                numerics: runtime.numerics(),
            },
            Some(&hardware),
            worker_limit,
        );

        let selected = select_kernel(catalog, (descriptor.id(), operation.attributes()), query)?;
        let kernel_index = catalog
            .kernels()
            .iter()
            .position(|kernel| std::ptr::eq(kernel, selected.kernel))
            .expect("selected catalog kernel");

        Ok(Self {
            source: None,
            tiled: None,
            physical: None,
            scratch: Box::new([]),
            operation: descriptor.id(),
            attributes: InvocationAttributes::capture(operation.attributes()),
            inputs: inputs.into(),
            outputs: output_specs
                .iter()
                .map(|spec| TensorSpec::new(spec.dtype, spec.layout.clone(), spec.device))
                .collect(),
            numerics: runtime.numerics(),
            failure: descriptor.failure(),
            aliases: descriptor.aliases().into(),
            kernel: selected.kernel.identity(),
            kernel_index,
            configuration: selected.configuration,
            hardware_epoch: hardware.epoch(),
            worker_limit,
            cost: selected.cost,
            fallback: selected.fallback,
            extension: super::Extension::None,
        })
    }

    /// Turns this plan into an [`Executable`] owning the schedule and the runtime's catalog.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the plan was made for another runtime's
    /// catalog.
    pub fn into_executable(self, runtime: &Runtime) -> Result<Arc<Executable>, TensorError> {
        if self.operation.catalog() != runtime.catalog().token() {
            return Err(TensorError::catalog("plan catalog mismatch"));
        }

        Ok(Arc::new(Executable {
            plan: self,
            catalog: Arc::clone(runtime.catalog()),
        }))
    }
}
