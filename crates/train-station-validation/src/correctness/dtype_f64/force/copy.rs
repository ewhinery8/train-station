//! F64 materialization schedules queried with the actual source view.

use train_station::F64_DTYPE;
use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::kernels::CopyKernel;
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;

use crate::correctness::cases::registered_kernel_paths;
use crate::correctness::cases_catalog::{RegisteredPath, host_has_feature};
use crate::correctness::oracle::{ForceConfig, keeps_concrete_schedules, listed_schedules};
use crate::{Fixture, ValidationError};

#[cfg(test)]
mod tests;

pub(super) fn force_configs(
    fixture: &Fixture,
    max_workers: u32,
) -> Result<Vec<ForceConfig>, ValidationError> {
    let tensors = fixture.import()?;
    let [_, source] = tensors.as_slice() else {
        return Err(ValidationError::setup(
            "F64 copy fixture needs destination and source",
        ));
    };

    let output = Layout::from_shape(source.shape(), 8)
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let inputs = [TensorSpec {
        dtype: source.dtype().identity(),
        layout: source.layout(),
        device: CPU_DEVICE,
    }];
    let outputs = [TensorSpec {
        dtype: F64_DTYPE.identity(),
        layout: &output,
        device: CPU_DEVICE,
    }];

    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        max_workers.clamp(1, 4),
    );

    let mut configs = Vec::new();
    for path in registered_kernel_paths("copy_f64")? {
        match path.name.as_str() {
            "copy_f64_cpu" => append::<0>(&path, query, &mut configs),
            "copy_f64_cpu_sse" => append::<1>(&path, query, &mut configs),
            "copy_f64_cpu_avx2" => append::<2>(&path, query, &mut configs),
            _ => return Err(ValidationError::setup("unhandled F64 copy kernel")),
        }
    }

    Ok(configs)
}

fn append<const ISA: u8>(
    path: &RegisteredPath,
    query: ConfigurationQuery<'_>,
    configs: &mut Vec<ForceConfig>,
) {
    let kernel = CopyKernel::<8, ISA>;
    if !kernel.supports(&(), query.signature()) {
        return;
    }

    let available = host_has_feature(path.feature.as_deref());
    // The scalar path has an opaque fallback. SIMD aliases require the concrete
    // register-tile schedules; a bare alias can decline an otherwise legal view.
    if ISA == 0 || !available {
        configs.push(ForceConfig::path(&path.name, &path.version, available));
    }

    if available {
        configs.extend(
            listed_schedules(&kernel, &(), query, keeps_concrete_schedules)
                .into_iter()
                .map(|schedule| ForceConfig::scheduled(&path.name, &path.version, schedule)),
        );
    }
}
