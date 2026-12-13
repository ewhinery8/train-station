//! Fused attribute tiles in the existing exhaustive F32 sweep.

use std::sync::Arc;

use train_station::kernel::IsaLane;
use train_station::plan::Executable;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use train_station::{BuiltinCpuProvider, GeluApproximation, Runtime, Tensor};

use super::exhaustive_isa::ForcedIsa;
use super::exhaustive_unary::{CLAMP_MAX, CLAMP_MIN, LEAKY_RELU_SLOPE};

pub(super) fn supports(family: &str) -> bool {
    matches!(family, "clamp" | "leaky_relu" | "gelu")
}

/// One owner-local, data-free compiled `neg -> attribute` tile plan.
pub(super) struct FusedLane {
    runtime: Runtime,
    artifact: Arc<Executable>,
    isa: IsaLane,
}

impl FusedLane {
    pub(super) fn new(family: &str, isa: ForcedIsa, length: usize) -> Result<Self, String> {
        let (features, lane) = match isa {
            ForcedIsa::Scalar => (CpuFeatures::none(), IsaLane::Scalar),
            ForcedIsa::Sse2 => (CpuFeatures::none().with_sse2(true), IsaLane::Sse),
            ForcedIsa::Avx2 => (
                CpuFeatures::none()
                    .with_sse2(true)
                    .with_avx2(true)
                    .with_fma(true),
                IsaLane::Avx2,
            ),
        };

        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .and_then(|builder| {
                builder
                    .fusion(true)
                    .cpu_features(features)
                    .cpu_execution(
                        CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly),
                    )
                    .dispatch_trace_limit(1)
                    .build()
            })
            .map_err(|error| error.to_string())?;

        let artifact = runtime
            .enter(|| {
                let input = Tensor::from_slice(&vec![0.0f32; length])?;
                let negated = input.neg()?;
                let output = match family {
                    "clamp" => negated.clamp(CLAMP_MIN, CLAMP_MAX)?,
                    "leaky_relu" => negated.leaky_relu(LEAKY_RELU_SLOPE)?,
                    "gelu" => negated.gelu(GeluApproximation::Erf)?,
                    _ => unreachable!("only attribute families construct a fused lane"),
                };
                drop(negated);
                output.executable()
            })
            .map_err(|error| error.to_string())?;

        require_tile(&artifact, lane)?;

        Ok(Self {
            runtime,
            artifact,
            isa: lane,
        })
    }

    pub(super) fn run(&self, inputs: &[f32]) -> Result<Vec<f32>, String> {
        // Negation is an exact sign-bit permutation, including NaN payloads. Undo it in
        // the input so the attribute sees precisely the direct sweep's original words.
        let inverted: Vec<_> = inputs
            .iter()
            .map(|input| f32::from_bits(input.to_bits() ^ 0x8000_0000))
            .collect();

        self.runtime.clear_selected_paths();
        let output = self
            .runtime
            .enter(|| {
                let input = Tensor::from_slice(&inverted)?;
                self.artifact
                    .run(&self.runtime, &[&input])?
                    .remove(0)
                    .to_vec::<f32>()
            })
            .map_err(|error| error.to_string())?;

        let paths = self.runtime.selected_paths();
        if paths.len() != 1 || paths[0].name != "interpreted_tile" || paths[0].isa() != self.isa {
            return Err(format!("fused exhaustive path changed: {paths:?}"));
        }

        Ok(output)
    }
}

fn require_tile(artifact: &Executable, isa: IsaLane) -> Result<(), String> {
    let plan = artifact.plan();
    if plan.tiled_configurations().is_empty()
        || plan.operation_count() != 2
        || plan.configuration().parameters().isa() != isa
    {
        return Err(format!(
            "expected a two-operation {isa:?} attribute tile; got {} with {} operations and {:?}",
            plan.kernel().name,
            plan.operation_count(),
            plan.configuration().parameters().isa()
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests;
