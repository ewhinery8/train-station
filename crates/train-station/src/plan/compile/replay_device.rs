//! Fenced trials of device-resident compiled applications.
//!
//! A device variant (or the ordinary-policy definition) is timed from binding to the
//! completion of every output: the work is fenced with the outputs' own submission
//! events, so the span covers launches, intermediate fences and execution exactly as a
//! production call pays them, and the host never reads a byte of device memory inside
//! it. Only after the span closes are the outputs copied to host memory; that copy is the
//! explicit correctness check, counted as validation time and never as trial time.
//! Reference runs instead execute the original ordered nodes before host observation.
use crate::error::{ErrorKind, TensorError};
use crate::execution::{Compare, Fault, Retained, TrialRun, Value, tensor_spans};
use crate::plan::compile::replay::{VariantReplay, fault, run_ordinary, run_source, run_variant};
use crate::plan::compile::select::Selected;
use crate::plan::compile::variants::VariantSet;
use crate::runtime::{MemoryDomain, Runtime};
use crate::tensor::Tensor;

/// Outputs as completed host tensors: host outputs unchanged, device outputs copied.
fn observed(runtime: &Runtime, outputs: Vec<Tensor>) -> Result<Vec<Tensor>, TensorError> {
    let cpu = runtime.cpu_device().ok_or_else(|| {
        TensorError::new(ErrorKind::Device, "no CPU observation device registered")
    })?;

    outputs
        .into_iter()
        .map(|output| {
            if output.device().memory_domain() == MemoryDomain::Host {
                return Ok(output);
            }

            let host = output.to_device(cpu)?;
            Value::realize(host.value())?;
            Ok(host)
        })
        .collect()
}

impl VariantReplay<'_> {
    /// One fenced trial of `chosen` (a variant at its schedule) or of the source.
    pub(in crate::plan) fn run_device(
        &self,
        (set, chosen): (&VariantSet, Option<Selected>),
        compare: Compare<'_>,
    ) -> Result<TrialRun, Fault> {
        let runtime = self.owner;
        let clock = runtime.tuning_clock();
        let started = clock();

        let outputs = match chosen {
            Some(selected) => run_variant((runtime, set), self.inputs, selected),
            None if matches!(compare, Compare::Keep) => run_source(set, runtime, self.inputs),
            None => run_ordinary(set, runtime, self.inputs),
        }
        .map_err(|error| fault(&error))?;

        // The fence: each output's last access has completed (a ready output is a no-op).
        for output in &outputs {
            Value::realize(output.value()).map_err(|error| fault(&error))?;
        }

        let finished = clock();
        let nanos = finished.saturating_sub(started);

        // Outside the timed span: the explicit correctness copy and the bitwise compare.
        let host = observed(runtime, outputs).map_err(|error| fault(&error))?;
        let spans = tensor_spans(&host).ok_or(Fault::Failed)?;

        let matches = match compare {
            Compare::Against(reference) => reference.matches(&spans),
            Compare::Skip | Compare::Keep => true,
        };

        let kept = if matches!(compare, Compare::Keep) {
            Some(Retained::of_outputs(host).ok_or(Fault::Failed)?)
        } else {
            None
        };
        let validation_nanos = clock().saturating_sub(finished);

        Ok(TrialRun {
            nanos,
            validation_nanos,
            matches,
            kept,
        })
    }
}
