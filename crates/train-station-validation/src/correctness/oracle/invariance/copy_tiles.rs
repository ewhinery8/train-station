//! Query copy/join schedules with the actual dtype, output shape and source layouts.

use train_station::Tensor;
use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;

use crate::Fixture;
use crate::correctness::oracle::invariance::catalog::names_of_attr;

pub(super) fn is_path(path: &str) -> bool {
    [
        "copy_f32_cpu",
        "copy_f64_cpu",
        "copy_host_cpu",
        "stack_cpu",
        "concatenate_cpu",
        "compact_cpu",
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

    let tensors = if path.starts_with("copy_") {
        if let [destination, source] = tensors.as_slice() {
            if path.starts_with("copy_f32_cpu") {
                match source.expand(destination.shape()) {
                    Ok(source) => vec![source],
                    Err(_) => return Vec::new(),
                }
            } else {
                vec![source.clone()]
            }
        } else {
            tensors
        }
    } else {
        tensors
    };

    let Some(first) = tensors.first() else {
        return Vec::new();
    };

    let joined = path.starts_with("stack_cpu") || path.starts_with("concatenate_cpu");
    let dim = if joined {
        let Ok(word) = attributes.try_into() else {
            return Vec::new();
        };
        i64::from_le_bytes(word) as isize
    } else {
        0
    };
    let output = if joined {
        let inputs: Vec<_> = tensors.iter().collect();
        let result = if path.starts_with("stack_cpu") {
            Tensor::stack(&inputs, dim)
        } else {
            Tensor::concatenate(&inputs, dim)
        };

        match result {
            Ok(output) => output,
            Err(_) => return Vec::new(),
        }
    } else {
        first.clone()
    };
    let Ok(layout) = Layout::from_shape(output.shape(), output.layout().element_stride()) else {
        return Vec::new();
    };
    let inputs: Vec<_> = tensors
        .iter()
        .map(|tensor| TensorSpec {
            dtype: tensor.dtype().identity(),
            layout: tensor.layout(),
            device: CPU_DEVICE,
        })
        .collect();
    let outputs = [TensorSpec {
        dtype: output.dtype().identity(),
        layout: &layout,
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

    let rank = first.rank() + usize::from(path.starts_with("stack_cpu"));
    let dim = if dim < 0 {
        (dim + rank as isize) as usize
    } else {
        dim as usize
    };

    if path.ends_with("_avx2") {
        names::<2>(path, dim, query)
    } else if path.ends_with("_sse") {
        names::<1>(path, dim, query)
    } else {
        names::<0>(path, dim, query)
    }
}

fn names<const ISA: u8>(
    path: &str,
    dim: usize,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)> {
    if path.starts_with("copy_f32_cpu") {
        names_of_attr(&train_station::kernels::CopyKernel::<4, ISA>, &(), query)
    } else if path.starts_with("copy_f64_cpu") {
        names_of_attr(&train_station::kernels::CopyKernel::<8, ISA>, &(), query)
    } else if path.starts_with("copy_host_cpu") {
        names_of_attr(&train_station::kernels::HostCopyKernel::<ISA>, &(), query)
    } else if path.starts_with("stack_cpu") {
        names_of_attr(&train_station::kernels::StackCpuKernel::<ISA>, &dim, query)
    } else if path.starts_with("concatenate_cpu") {
        names_of_attr(
            &train_station::kernels::ConcatenateCpuKernel::<ISA>,
            &dim,
            query,
        )
    } else {
        names_of_attr(&train_station::kernels::CompactCpuKernel::<ISA>, &(), query)
    }
}
