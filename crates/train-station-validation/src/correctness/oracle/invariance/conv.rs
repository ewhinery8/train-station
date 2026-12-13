//! Enumerate the convolution kernel's actual shape-bound configurations.
use train_station::Tensor;
use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::kernels::ConvCpuKernel;
use train_station::operation::{Numerics, TensorSpec};
use train_station::ops::Conv;
use train_station::runtime::CPU_DEVICE;

use super::ForceConfig;
use crate::correctness::oracle::invariance::catalog::names_of_attr;
use crate::{Fixture, contract::ConvWords};

pub(super) fn adjoints(configs: &[ForceConfig]) -> Vec<ForceConfig> {
    // Both operations use convolution_candidates: cache-derived Kc and every
    // identity are shared; binding recomputes geometry, tiles and resources for
    // the actual adjoint signature. fit_team_tiles does not change Kc.
    configs
        .iter()
        .map(|config| ForceConfig {
            name: config.name.replacen("_cpu_", "_adjoint_cpu_", 1),
            ..config.clone()
        })
        .collect()
}

pub(super) fn schedules(
    path: &str,
    fixture: &Fixture,
    attributes: &[u8],
    limit: u32,
) -> Vec<(String, u32)> {
    let Ok(inputs) = fixture.import() else {
        return Vec::new();
    };
    let Ok(words) = ConvWords::decode(attributes) else {
        return Vec::new();
    };

    if path.starts_with("conv1d_") {
        listed::<1>(path, &inputs, words, limit)
    } else {
        listed::<2>(path, &inputs, words, limit)
    }
}

fn listed<const D: usize>(
    path: &str,
    inputs: &[Tensor],
    words: ConvWords,
    limit: u32,
) -> Vec<(String, u32)> {
    if inputs.len() < 2 {
        return Vec::new();
    }

    let Ok(options) = words.options::<D>() else {
        return Vec::new();
    };
    let Ok(attributes) = Conv::<D>::new(inputs[0].layout(), inputs[1].layout(), options) else {
        return Vec::new();
    };
    let attributes = attributes.with_bias(inputs.len() == 3);
    let specs: Vec<_> = inputs
        .iter()
        .map(|input| TensorSpec::new(input.dtype().identity(), input.layout(), CPU_DEVICE))
        .collect();
    let Ok(train_station::operation::InferredOutputs::One(output)) =
        <Conv<D> as train_station::operation::Operation>::infer(&attributes, &specs)
    else {
        return Vec::new();
    };
    let outputs = [TensorSpec::new(output.dtype, &output.layout, output.device)];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &specs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    let kernel = if path.ends_with("avx512") {
        ConvCpuKernel::<D>::avx512()
    } else if path.ends_with("avx2") {
        ConvCpuKernel::<D>::avx2()
    } else {
        ConvCpuKernel::<D>::scalar()
    };

    names_of_attr(&kernel, &attributes, query)
}

#[cfg(test)]
mod tests;
