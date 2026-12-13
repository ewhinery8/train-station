//! Schedules of the real heterogeneous, two-output forward kernel.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::kernels::{
    CrossEntropyCpuAvx2Kernel, CrossEntropyCpuAvx512Kernel, CrossEntropyCpuScalarKernel,
    CrossEntropyCpuSseKernel,
};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, F64_DTYPE};

use super::catalog::names_of_attr;
use crate::Fixture;
use crate::contract::CrossEntropyWords;

pub(super) fn schedules(
    path: &str,
    fixture: &Fixture,
    attributes: &[u8],
    limit: u32,
) -> Vec<(String, u32)> {
    let Ok(tensors) = fixture.import() else {
        return Vec::new();
    };
    let [input, target, weights @ ..] = tensors.as_slice() else {
        return Vec::new();
    };
    let Ok(options) = CrossEntropyWords::decode(attributes).and_then(CrossEntropyWords::options)
    else {
        return Vec::new();
    };

    let output = match weights {
        [] => input.cross_entropy_with(target, options),
        [weight] => input.cross_entropy_weighted_with(target, weight, options),
        _ => return Vec::new(),
    };
    let Ok(output) = output else {
        return Vec::new();
    };

    let statistics_dtype = if input.dtype().identity() == F64_DTYPE.identity() {
        F64_DTYPE
    } else {
        F32_DTYPE
    };
    let class_axis = usize::from(input.layout().rank() > 1);
    let rows = input
        .layout()
        .shape()
        .iter()
        .enumerate()
        .filter(|(axis, _)| *axis != class_axis)
        .map(|(_, &extent)| extent)
        .product();
    let statistics = Layout::from_shape(&[rows, 2], statistics_dtype.element_stride())
        .expect("inferred statistics");
    let inputs = tensors
        .iter()
        .map(|tensor| TensorSpec {
            dtype: tensor.dtype().identity(),
            layout: tensor.layout(),
            device: CPU_DEVICE,
        })
        .collect::<Vec<_>>();
    let outputs = [
        TensorSpec {
            dtype: output.dtype().identity(),
            layout: output.layout(),
            device: CPU_DEVICE,
        },
        TensorSpec {
            dtype: statistics_dtype.identity(),
            layout: &statistics,
            device: CPU_DEVICE,
        },
    ];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    if path.ends_with("avx512") {
        names_of_attr(&CrossEntropyCpuAvx512Kernel, &options, query)
    } else if path.ends_with("avx2") {
        names_of_attr(&CrossEntropyCpuAvx2Kernel, &options, query)
    } else if path.ends_with("sse") {
        names_of_attr(&CrossEntropyCpuSseKernel, &options, query)
    } else {
        names_of_attr(&CrossEntropyCpuScalarKernel, &options, query)
    }
}

#[cfg(test)]
mod tests;
