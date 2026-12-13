//! Explicit CUDA kernel identities in the existing correctness/timing protocol.
//! CPU requests never initialize or depend on a CUDA runtime.
use train_station::{RuntimeBuilder, TensorError};

use crate::worker::CaseRequest;

pub(crate) const PATH_SCALAR: u32 = u32::MAX - 1;
pub(crate) const PATH_VECTOR: u32 = u32::MAX - 2;
pub(crate) const PATH_UPLOAD: u32 = u32::MAX - 3;
pub(crate) const PATH_DOWNLOAD: u32 = u32::MAX - 4;
pub(crate) const CONTEXT: &str = "cuda-validation";
/// Protocol name of the four-lane vector Add and Mul; it selects the `cuda-vector` kernel.
pub(crate) const VECTOR_CONTEXT: &str = "cuda-validation-vector";

/// Only a real forced CUDA kernel identity selects this backend; native work
/// follows the same selector and rejects unsupported recipes in its CUDA context.
pub(crate) fn request(request: &CaseRequest) -> Option<u32> {
    let path = request.force_path()?;

    if path.name() == "cuda-transfer" && path.version() == "1.0.0" {
        return transfer_direction(request).map(|direction| {
            if direction == 0 {
                PATH_UPLOAD
            } else {
                PATH_DOWNLOAD
            }
        });
    }

    if path.version() != "1.0.0" || !matches!(request.operation_name(), "add" | "mul" | "matmul") {
        return None;
    }

    match path.name() {
        CONTEXT => Some(PATH_SCALAR),
        VECTOR_CONTEXT if request.operation_name() != "matmul" => Some(PATH_VECTOR),
        _ => None,
    }
}

pub(crate) fn builder(
    mut builder: RuntimeBuilder,
    path: u32,
) -> Result<RuntimeBuilder, TensorError> {
    #[cfg(feature = "cuda-provider")]
    {
        let provider = train_station::cuda::CudaProvider::try_new(0, CONTEXT)?;
        let device = provider.install_device(&mut builder)?;

        if matches!(path, PATH_UPLOAD | PATH_DOWNLOAD) {
            return Ok(if path == PATH_DOWNLOAD {
                builder.default_device(device)
            } else {
                builder
            });
        }

        let kernel = if path == PATH_VECTOR {
            "cuda-vector"
        } else {
            device.context()
        };

        Ok(builder
            .default_device(device)
            .dispatch_mode(train_station::kernel::DispatchMode::force(kernel, "1.0.0")))
    }

    #[cfg(not(feature = "cuda-provider"))]
    {
        let _ = (&mut builder, path);
        Err(TensorError::new(
            train_station::ErrorKind::Device,
            "CUDA validation requires cuda-provider feature",
        ))
    }
}

/// Compiled `(x + y) * z` probe paths on CUDA 0 (operand mode 3: three distinct buffers).
/// 7: generated fusion, ordinary launches, analytical schedule, every size served.
/// 8: as 7 with pooled CUDA graph instances. 9: the same runtime with specialization
/// disabled (the host-fenced unfused Add then Mul). 10: as 7 with the default 1,024-element
/// floor. 11: as 7 after an explicit `Runtime::prepare` of the device candidates.
pub(crate) const CHAIN_FUSED: u32 = 7;
#[cfg(feature = "cuda-provider")]
pub(crate) const CHAIN_GRAPH: u32 = 8;
#[cfg(feature = "cuda-provider")]
pub(crate) const CHAIN_UNFUSED: u32 = 9;
#[cfg(feature = "cuda-provider")]
pub(crate) const CHAIN_FLOOR: u32 = 10;
pub(crate) const CHAIN_TUNED: u32 = 11;

#[inline]
pub(crate) const fn chain_path(path: u32) -> bool {
    path >= CHAIN_FUSED && path <= CHAIN_TUNED
}

/// True for the explicit chain probe on a CUDA path; both workers then use CUDA 0.
pub(crate) fn chain_request(request: &CaseRequest) -> bool {
    crate::developer::fusion::compiled_request(request.operation_name(), request.attributes())
        .is_some_and(|(mode, path)| mode == 3 && chain_path(path))
}

#[cfg(feature = "cuda-provider")]
thread_local! {
    static FUSED: std::cell::RefCell<Option<train_station::cuda::CudaFusedProvider>> =
        const { std::cell::RefCell::new(None) };
}

/// The device-tuning recipe: explicit preparation only, gates lowered so a
/// one-call device region is eligible, nine candidates and a trial scratch large enough for
/// the largest panel output.
#[cfg(feature = "cuda-provider")]
fn tuned_policy() -> train_station::runtime::TuningPolicy {
    use std::time::Duration;
    train_station::runtime::TuningPolicy::default()
        .with_mode(train_station::runtime::TuningMode::Explicit)
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
        .with_candidates(9)
        .with_scratch_bytes(256 << 20)
        .with_trial_ceiling(Duration::from_millis(200))
        .with_session_budget(Duration::from_secs(10))
        .with_owner_budget(Duration::from_secs(120))
        .with_prepare_budget(Duration::from_secs(60))
}

/// The CUDA runtime of a chain path: the CUDA provider, its generated-fusion provider (graph
/// instances only for [`CHAIN_GRAPH`]) and CUDA 0 as the default device. Tuning is disabled
/// except for [`CHAIN_TUNED`], so the other arms measure the analytical schedule.
pub(crate) fn chain_builder(
    mut builder: RuntimeBuilder,
    path: u32,
) -> Result<RuntimeBuilder, TensorError> {
    #[cfg(feature = "cuda-provider")]
    {
        use train_station::cuda::{CudaFusedProvider, CudaProvider, FusedOptions};
        use train_station::runtime::{TuningMode, TuningPolicy};

        let provider = CudaProvider::try_new(0, CONTEXT)?;
        let device = provider.install_device(&mut builder)?;
        let fused = CudaFusedProvider::try_new(&provider)?
            .options(FusedOptions::new().with_graphs(path == CHAIN_GRAPH))?;
        FUSED.with(|cell| *cell.borrow_mut() = Some(fused.clone()));

        let policy = if path == CHAIN_TUNED {
            tuned_policy()
        } else {
            TuningPolicy::new().with_mode(TuningMode::Disabled)
        };

        builder.default_device(device).tuning(policy).install(fused)
    }

    #[cfg(not(feature = "cuda-provider"))]
    {
        let _ = (&mut builder, path);
        Err(TensorError::new(
            train_station::ErrorKind::Device,
            "CUDA validation requires cuda-provider feature",
        ))
    }
}

/// The compiled `(x + y) * z` of a chain path for operands of `rank` axes.
pub(crate) fn chain_compile(
    runtime: &train_station::Runtime,
    path: u32,
    rank: usize,
) -> Result<std::sync::Arc<train_station::plan::Executable>, TensorError> {
    #[cfg(feature = "cuda-provider")]
    {
        use train_station::plan::{
            CompileLimits, CompileOptions, Specialization, SpecializationPolicy,
        };

        let fused = FUSED
            .with(|cell| cell.borrow().clone())
            .ok_or_else(|| TensorError::new(train_station::ErrorKind::Device, "no CUDA runtime"))?;
        let definition = fused.definition(runtime, rank)?;

        let options = if path == CHAIN_UNFUSED {
            CompileOptions::new().policy(SpecializationPolicy::Disabled)
        } else {
            let min_elements = if path == CHAIN_FLOOR {
                CompileLimits::DEFAULT.min_elements
            } else {
                1
            };
            CompileOptions::new()
                .limits(CompileLimits {
                    min_elements,
                    ..CompileLimits::DEFAULT
                })
                .specialize(Specialization::Shape)
        };

        runtime.compile(&definition, options)
    }

    #[cfg(not(feature = "cuda-provider"))]
    {
        let _ = (runtime, path, rank);
        Err(TensorError::new(
            train_station::ErrorKind::Device,
            "CUDA validation requires cuda-provider feature",
        ))
    }
}

/// Separate terminal copies; resident computation and result export are different lifecycles.
pub(crate) fn transfer_direction(request: &CaseRequest) -> Option<u32> {
    if request.operation_name() != "graph_probe" {
        return None;
    }

    let (words, rest) = request.attributes().as_chunks::<4>();
    if !rest.is_empty()
        || words.len() != 3
        || words[0] != 35u32.to_le_bytes()
        || words[1] != 1u32.to_le_bytes()
    {
        return None;
    }

    let direction = u32::from_le_bytes(words[2]);
    (direction <= 1).then_some(direction)
}

/// Whether a forced-path name selects one of the CUDA protocol identities.
pub(crate) fn is_selector_name(name: &str) -> bool {
    matches!(name, CONTEXT | VECTOR_CONTEXT | "cuda-transfer")
}

pub(crate) fn is_device(request: &CaseRequest) -> bool {
    self::request(request).is_some() || chain_request(request)
}
