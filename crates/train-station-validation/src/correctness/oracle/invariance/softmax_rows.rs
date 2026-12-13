//! Row schedules use the fixture's axis and the operation's actual output layout.

use train_station::ReduceOptions;
use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;

use super::catalog::names_of_attr;
use crate::Fixture;

#[allow(clippy::too_many_arguments)]
pub(super) fn schedules(
    path: &str,
    fixture: &Fixture,
    attributes: &[u8],
    limit: u32,
) -> Vec<(String, u32)> {
    let Ok(tensors) = fixture.import() else {
        return Vec::new();
    };
    let Some(input) = tensors.first() else {
        return Vec::new();
    };

    let dim = if attributes.len() >= 8 {
        i64::from_le_bytes(attributes[..8].try_into().unwrap())
    } else {
        -1
    };
    let options = crate::contract::LogSumExpAttributes::decode(attributes)
        .map(|attributes| attributes.options().clone())
        .unwrap_or_else(|_| ReduceOptions::new([dim as isize], false));

    let result = if path.starts_with("softmax_cpu_") {
        input.softmax(dim as isize)
    } else if path.starts_with("log_softmax_cpu_") {
        input.log_softmax(dim as isize)
    } else {
        input.logsumexp_dims(&options)
    };

    let Ok(output) = result else {
        return Vec::new();
    };

    let inputs = [TensorSpec {
        dtype: input.dtype().identity(),
        layout: input.layout(),
        device: CPU_DEVICE,
    }];
    let outputs = [TensorSpec {
        dtype: output.dtype().identity(),
        layout: output.layout(),
        device: CPU_DEVICE,
    }];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    row_names(path, (dim, options), query)
}

fn row_names(
    path: &str,
    (dim, options): (i64, ReduceOptions),
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)> {
    macro_rules! names {
        ($attributes:expr, $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident) => {
            if path.ends_with("avx512") {
                names_of_attr(&train_station::kernels::$avx512, $attributes, query)
            } else if path.ends_with("avx2") {
                names_of_attr(&train_station::kernels::$avx2, $attributes, query)
            } else if path.ends_with("sse") {
                names_of_attr(&train_station::kernels::$sse, $attributes, query)
            } else {
                names_of_attr(&train_station::kernels::$scalar, $attributes, query)
            }
        };
    }

    if path.starts_with("softmax_cpu_") {
        names!(
            &dim,
            SoftmaxCpuScalarKernel,
            SoftmaxCpuSseKernel,
            SoftmaxCpuAvx2Kernel,
            SoftmaxCpuAvx512Kernel
        )
    } else if path.starts_with("log_softmax_cpu_") {
        names!(
            &dim,
            LogSoftmaxCpuScalarKernel,
            LogSoftmaxCpuSseKernel,
            LogSoftmaxCpuAvx2Kernel,
            LogSoftmaxCpuAvx512Kernel
        )
    } else {
        names!(
            &options,
            LogSumExpCpuScalarKernel,
            LogSumExpCpuSseKernel,
            LogSumExpCpuAvx2Kernel,
            LogSumExpCpuAvx512Kernel
        )
    }
}
