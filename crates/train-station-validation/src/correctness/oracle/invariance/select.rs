//! Force schedules of `gather`, `index_select`, `masked_select`, `masked_fill_`,
//! `scatter`, `scatter_add` and `masked_scatter_`.
//!
//! The kernels list their own team schedules from the issued traffic of the
//! fixture's real layouts. The output layout comes from the operation itself
//! (the mask count of `masked_select` and the axis of `index_select` are data),
//! never from a copy of its shape rule here. A fixture whose operation fails
//! lists nothing; the baseline case already reported that failure.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::kernels::{
    GatherCpuKernel, IndexSelectCpuKernel, MaskedFillCpuAvx2Kernel, MaskedFillCpuKernel,
    MaskedFillCpuSseKernel, MaskedScatterCpuKernel, MaskedSelectCpuAvx2Kernel,
    MaskedSelectCpuKernel, ScatterAddCpuKernel, ScatterCpuKernel,
};
use train_station::operation::{Numerics, Operation, TensorSpec};
use train_station::ops::{MaskedFill, MaskedFillValue, MaskedScatter};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{Scatter, Tensor};

use crate::correctness::oracle::invariance::catalog::names_of_attr;
use crate::fixture::Fixture;

/// Whether `path` is one of the selection or scatter kernels.
pub(super) fn is_select_path(path: &str) -> bool {
    path.starts_with("where_cond_cpu_")
        || matches!(
            path,
            "gather_cpu"
                | "index_select_cpu"
                | "masked_select_cpu"
                | "masked_select_cpu_avx2"
                | "masked_fill_cpu"
                | "masked_fill_cpu_sse"
                | "masked_fill_cpu_avx2"
                | "scatter_cpu"
                | "scatter_add_cpu"
                | "masked_scatter_cpu"
        )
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
    let Some(output) = output_tensor(path, &tensors, attributes) else {
        return Vec::new();
    };

    let specs: Vec<TensorSpec<&Layout>> = tensors
        .iter()
        .map(|tensor| TensorSpec {
            dtype: tensor.dtype().identity(),
            layout: tensor.layout(),
            device: CPU_DEVICE,
        })
        .collect();

    let outputs = [TensorSpec {
        dtype: output.dtype().identity(),
        layout: output.layout(),
        device: CPU_DEVICE,
    }];

    let signature = KernelSignature {
        inputs: &specs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let query = ConfigurationQuery::new(signature, None, limit);
    let rank = tensors.first().map_or(0, Tensor::rank);

    match path {
        "where_cond_cpu_scalar" => names_of_attr(
            &train_station::kernels::WhereCondCpuScalarKernel,
            &(),
            query,
        ),
        "where_cond_cpu_sse" => {
            names_of_attr(&train_station::kernels::WhereCondCpuSseKernel, &(), query)
        }
        "where_cond_cpu_avx2" => {
            names_of_attr(&train_station::kernels::WhereCondCpuAvx2Kernel, &(), query)
        }
        "where_cond_cpu_avx512" => names_of_attr(
            &train_station::kernels::WhereCondCpuAvx512Kernel,
            &(),
            query,
        ),
        "gather_cpu" => names_of_attr(&GatherCpuKernel, &dim(attributes, rank), query),
        "index_select_cpu" => names_of_attr(&IndexSelectCpuKernel, &dim(attributes, rank), query),
        "masked_select_cpu" | "masked_select_cpu_avx2" => {
            let Ok(discovery) = tensors[0].masked_select_discovery(&tensors[1]) else {
                return Vec::new();
            };
            if path == "masked_select_cpu" {
                names_of_attr(&MaskedSelectCpuKernel, &discovery, query)
            } else {
                names_of_attr(&MaskedSelectCpuAvx2Kernel, &discovery, query)
            }
        }
        "masked_fill_cpu_sse" => names_of_attr(
            &MaskedFillCpuSseKernel,
            &MaskedFillValue::from(0.0f32),
            query,
        ),
        "masked_fill_cpu_avx2" => names_of_attr(
            &MaskedFillCpuAvx2Kernel,
            &MaskedFillValue::from(0.0f32),
            query,
        ),
        "scatter_cpu" => names_of_attr(&ScatterCpuKernel, &dim(attributes, rank), query),
        "scatter_add_cpu" => names_of_attr(&ScatterAddCpuKernel, &dim(attributes, rank), query),
        "masked_scatter_cpu" => {
            let Ok(operation) =
                MaskedScatter::new().discover(&[&tensors[0], &tensors[1], &tensors[2]])
            else {
                return Vec::new();
            };
            names_of_attr(&MaskedScatterCpuKernel, operation.attributes(), query)
        }
        _ => names_of_attr(&MaskedFillCpuKernel, &MaskedFillValue::from(0.0f32), query),
    }
}

/// The operation's own result, which fixes its output layout.
fn output_tensor(path: &str, tensors: &[Tensor], attributes: &[u8]) -> Option<Tensor> {
    if let [target, other, third] = tensors {
        if path.starts_with("where_cond_cpu_") {
            return target.where_cond(other, third).ok();
        }

        return match path {
            "scatter_cpu" => target
                .scatter(Scatter {
                    dim: signed_dim(attributes)?,
                    index: other,
                    source: third,
                })
                .ok(),
            "scatter_add_cpu" => target
                .scatter_add(Scatter {
                    dim: signed_dim(attributes)?,
                    index: other,
                    source: third,
                })
                .ok(),
            "masked_scatter_cpu" => target
                .apply_inputs(MaskedScatter::new(), &[other, third])
                .ok(),
            _ => None,
        };
    }

    let [source, other] = tensors else {
        return None;
    };

    match path {
        "gather_cpu" => source.gather(signed_dim(attributes)?, other).ok(),
        "index_select_cpu" => source.index_select(signed_dim(attributes)?, other).ok(),
        "masked_select_cpu" | "masked_select_cpu_avx2" => source.masked_select(other).ok(),
        _ => source
            .apply_inputs(
                MaskedFill::new(f32::from_le_bytes(attributes.try_into().ok()?)),
                &[other],
            )
            .ok(),
    }
}

fn signed_dim(attributes: &[u8]) -> Option<isize> {
    let bytes: [u8; 8] = attributes.get(..8)?.try_into().ok()?;
    isize::try_from(i64::from_le_bytes(bytes)).ok()
}

/// The wrapped axis, only read by the axis kernels; the others ignore it.
fn dim(attributes: &[u8], rank: usize) -> usize {
    let extent = rank.max(1) as isize;
    signed_dim(attributes).map_or(0, |dim| {
        usize::try_from(if dim < 0 { dim + extent } else { dim }).unwrap_or(0)
    })
}
