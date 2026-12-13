//! Force schedules of the `ReduceOptions` reductions (`sum_dims`, `product`, `mean`, `min`,
//! `max`, `argmin`, `argmax`, `any`, `all`).
//!
//! These kernels list their team schedules from the reduced extent of the case's own options
//! and the issued bytes of the output the operation publishes (Bool for the masks, I64 for the
//! index reductions). The output layout and dtype come from the operation's own result, never
//! from a copy of its shape rule here. A fixture whose operation fails lists nothing (the
//! baseline case already reported that failure); attributes that do not decode default
//! to the last axis, dropping it, like callers that carry no options.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::{ReduceOptions, Tensor};

use crate::correctness::oracle::invariance::catalog::{names_of_attr, reduction_schedules};
use crate::fixture::Fixture;

/// Whether `path` is one of the option-carrying reduction kernels.
pub(super) fn is_reduction_path(path: &str) -> bool {
    [
        "sum_dims_cpu_",
        "product_cpu_",
        "product_complex_cpu",
        "mean_complex_cpu",
        "mean_cpu_",
        "min_cpu_",
        "max_cpu_",
        "min_dim_cpu_",
        "max_dim_cpu_",
        "min_all_cpu_",
        "max_all_cpu_",
        "min_dim_int_cpu_",
        "max_dim_int_cpu_",
        "min_all_int_cpu_",
        "max_all_int_cpu_",
        "argmin_cpu_",
        "argmax_cpu_",
        "any_cpu_",
        "all_cpu_",
    ]
    .iter()
    .any(|prefix| path.starts_with(prefix))
}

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

    let options = if path.contains("_all_cpu_") || path.contains("_all_int_cpu_") {
        // The full overloads carry no attributes and reduce every axis.
        ReduceOptions::all()
    } else {
        ReduceOptions::decode(attributes).unwrap_or_else(|_| ReduceOptions::new([-1isize], false))
    };

    let Some(published) = output_tensors(path, input, &options) else {
        return Vec::new();
    };

    let inputs = [TensorSpec {
        dtype: input.dtype().identity(),
        layout: input.layout(),
        device: CPU_DEVICE,
    }];
    let outputs: Vec<_> = published
        .iter()
        .map(|output| TensorSpec {
            dtype: output.dtype().identity(),
            layout: output.layout(),
            device: CPU_DEVICE,
        })
        .collect();

    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let query = ConfigurationQuery::new(signature, None, limit);

    if let Some(names) = overload_schedules(path, &options, query) {
        return names;
    }

    reduction_schedules(path, &options, query)
}

/// The schedules of the `min`/`max` overload kernels: `min_dim`/`max_dim` (values and
/// indices) and the full `min_all`/`max_all`.
fn overload_schedules(
    path: &str,
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
) -> Option<Vec<(String, u32)>> {
    use train_station::kernels::{
        MaxAllCpuScalarKernel, MaxAllIntCpuAvx2Kernel, MaxAllIntCpuSseKernel,
        MaxDimCpuScalarKernel, MaxDimIntCpuAvx2Kernel, MaxDimIntCpuSseKernel,
        MinAllCpuScalarKernel, MinAllIntCpuAvx2Kernel, MinAllIntCpuSseKernel,
        MinDimCpuScalarKernel, MinDimIntCpuAvx2Kernel, MinDimIntCpuSseKernel,
    };

    let names = match path {
        "min_dim_cpu_scalar" => names_of_attr(&MinDimCpuScalarKernel, options, query),
        "max_dim_cpu_scalar" => names_of_attr(&MaxDimCpuScalarKernel, options, query),
        "min_all_cpu_scalar" => names_of_attr(&MinAllCpuScalarKernel, options, query),
        "max_all_cpu_scalar" => names_of_attr(&MaxAllCpuScalarKernel, options, query),
        "min_dim_int_cpu_sse" => names_of_attr(&MinDimIntCpuSseKernel, options, query),
        "min_dim_int_cpu_avx2" => names_of_attr(&MinDimIntCpuAvx2Kernel, options, query),
        "max_dim_int_cpu_sse" => names_of_attr(&MaxDimIntCpuSseKernel, options, query),
        "max_dim_int_cpu_avx2" => names_of_attr(&MaxDimIntCpuAvx2Kernel, options, query),
        "min_all_int_cpu_sse" => names_of_attr(&MinAllIntCpuSseKernel, options, query),
        "min_all_int_cpu_avx2" => names_of_attr(&MinAllIntCpuAvx2Kernel, options, query),
        "max_all_int_cpu_sse" => names_of_attr(&MaxAllIntCpuSseKernel, options, query),
        "max_all_int_cpu_avx2" => names_of_attr(&MaxAllIntCpuAvx2Kernel, options, query),
        _ => return None,
    };

    Some(names)
}

/// The operation's own results, which fix the output layouts and dtypes: one tensor, or the
/// values and indices of the paired `min`/`max` overload.
fn output_tensors(path: &str, input: &Tensor, options: &ReduceOptions) -> Option<Vec<Tensor>> {
    let axis = || options.dims().first().copied();

    if path.starts_with("min_dim_cpu_")
        || path.starts_with("max_dim_cpu_")
        || path.starts_with("min_dim_int_cpu_")
        || path.starts_with("max_dim_int_cpu_")
    {
        let (values, indices) = if path.starts_with("min_dim_") {
            input.min_dim(axis()?, options.keepdim())
        } else {
            input.max_dim(axis()?, options.keepdim())
        }
        .ok()?;
        return Some(vec![values, indices]);
    }

    let result = if path.starts_with("min_all_cpu_") || path.starts_with("min_all_int_cpu_") {
        input.min()
    } else if path.starts_with("max_all_cpu_") || path.starts_with("max_all_int_cpu_") {
        input.max()
    } else if path.starts_with("sum_dims_cpu_") {
        input.sum_dims(options)
    } else if path.starts_with("product_cpu_") || path == "product_complex_cpu" {
        input.product_dims(options)
    } else if path.starts_with("mean_cpu_") || path == "mean_complex_cpu" {
        input.mean_dims(options)
    } else if path.starts_with("min_cpu_") {
        input.min_dims(options)
    } else if path.starts_with("max_cpu_") {
        input.max_dims(options)
    } else if path.starts_with("argmin_cpu_") {
        input.argmin(axis(), options.keepdim())
    } else if path.starts_with("argmax_cpu_") {
        input.argmax(axis(), options.keepdim())
    } else if path.starts_with("any_cpu_") {
        input.apply(train_station::ops::Any::new(options.clone()))
    } else {
        input.apply(train_station::ops::All::new(options.clone()))
    };

    result.ok().map(|output| vec![output])
}
