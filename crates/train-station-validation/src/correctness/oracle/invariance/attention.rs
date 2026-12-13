//! Typed composition forces the actual safe-softmax score layout and opmath dtype.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, F64_DTYPE};

use super::catalog::names_of_attr;
use crate::Fixture;

pub(super) fn schedules(path: &str, fixture: &Fixture, limit: u32) -> Vec<(String, u32)> {
    let [query, key, ..] = fixture.tensors() else {
        return Vec::new();
    };

    let shapes = [query.shape(), key.shape()];
    let prefix = crate::correctness::oracle::broadcast_shape(
        &shapes
            .iter()
            .map(|shape| shape[..shape.len() - 2].to_vec())
            .collect::<Vec<_>>(),
    );
    let mut shape = prefix;
    shape.extend([
        query.shape()[query.shape().len() - 2],
        key.shape()[key.shape().len() - 2],
    ]);

    let wide = fixture.bases()[0].dtype() == "f64";
    let Ok(layout) = Layout::from_shape(&shape, if wide { 8 } else { 4 }) else {
        return Vec::new();
    };

    let specs = [TensorSpec {
        dtype: if wide { F64_DTYPE } else { F32_DTYPE }.identity(),
        layout: &layout,
        device: CPU_DEVICE,
    }];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &specs,
            outputs: &specs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    if path.ends_with("avx512") {
        names_of_attr(&train_station::kernels::SoftmaxCpuAvx512Kernel, &-1, query)
    } else if path.ends_with("avx2") {
        names_of_attr(&train_station::kernels::SoftmaxCpuAvx2Kernel, &-1, query)
    } else if path.ends_with("sse") {
        names_of_attr(&train_station::kernels::SoftmaxCpuSseKernel, &-1, query)
    } else {
        names_of_attr(&train_station::kernels::SoftmaxCpuScalarKernel, &-1, query)
    }
}
