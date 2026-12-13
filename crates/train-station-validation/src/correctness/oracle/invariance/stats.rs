//! Moment and norm schedules from the fixture's actual attributes and result.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::{NormOptions, VarOptions};

use super::catalog::names_of_attr;
use crate::Fixture;

pub(super) fn is_stats_path(path: &str) -> bool {
    ["var_cpu_", "std_cpu_", "norm_cpu_"]
        .iter()
        .any(|prefix| path.starts_with(prefix))
}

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

    if path.starts_with("norm_cpu_") {
        let Ok(options) = NormOptions::decode(attributes) else {
            return Vec::new();
        };

        let Ok(output) = input.norm_dims(&options) else {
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

        return norm_names(path, &options, query);
    }

    let Ok(options) = VarOptions::decode(attributes) else {
        return Vec::new();
    };

    let result = if path.starts_with("var_cpu_") {
        input.var_dims(&options)
    } else {
        input.std_dims(&options)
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

    moment_names(path, &options, query)
}

fn norm_names(
    path: &str,
    options: &NormOptions,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)> {
    use train_station::kernels::{
        NormCpuAvx2Kernel, NormCpuAvx512Kernel, NormCpuScalarKernel, NormCpuSseKernel,
    };

    if path.ends_with("avx512") {
        names_of_attr(&NormCpuAvx512Kernel, options, query)
    } else if path.ends_with("avx2") {
        names_of_attr(&NormCpuAvx2Kernel, options, query)
    } else if path.ends_with("sse") {
        names_of_attr(&NormCpuSseKernel, options, query)
    } else {
        names_of_attr(&NormCpuScalarKernel, options, query)
    }
}

fn moment_names(
    path: &str,
    options: &VarOptions,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)> {
    use train_station::kernels::{
        StdCpuAvx2Kernel, StdCpuAvx512Kernel, StdCpuScalarKernel, StdCpuSseKernel,
        VarCpuAvx2Kernel, VarCpuAvx512Kernel, VarCpuScalarKernel, VarCpuSseKernel,
    };

    if path.starts_with("std_cpu_") {
        if path.ends_with("avx512") {
            names_of_attr(&StdCpuAvx512Kernel, options, query)
        } else if path.ends_with("avx2") {
            names_of_attr(&StdCpuAvx2Kernel, options, query)
        } else if path.ends_with("sse") {
            names_of_attr(&StdCpuSseKernel, options, query)
        } else {
            names_of_attr(&StdCpuScalarKernel, options, query)
        }
    } else if path.ends_with("avx512") {
        names_of_attr(&VarCpuAvx512Kernel, options, query)
    } else if path.ends_with("avx2") {
        names_of_attr(&VarCpuAvx2Kernel, options, query)
    } else if path.ends_with("sse") {
        names_of_attr(&VarCpuSseKernel, options, query)
    } else {
        names_of_attr(&VarCpuScalarKernel, options, query)
    }
}
