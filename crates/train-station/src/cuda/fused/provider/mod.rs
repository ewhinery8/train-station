//! Generated fusion of strict F32 Add/Mul chains on a CUDA context.
//!
//! At [`Runtime::compile`](crate::Runtime::compile) the generator recognizes the region, emits PTX
//! ([`ptx`](crate::cuda::fused::ptx)), loads it through the driver's JIT and returns an entry that
//! launches it. Any region it does not serve is declined, and the runtime keeps the unfused
//! device expression. A failure after the launch started is terminal and never replayed.
//!
//! The entry offers up to eight (block, width) schedules to tuning. Every distinct block is one
//! module loaded at compile time, so each schedule is launchable before the first trial; a
//! candidate module the driver rejects is dropped, while a failure of the default fails the
//! generation.
//!
//! At launch the host picks the vector width from the actual pointers: width two needs
//! eight-byte alignment, widths four and eight need 16-byte alignment, and at least one full
//! thread's elements must exist; otherwise it runs the scalar entry. Inputs that require
//! gradients expand to the ordinary composition before reaching this generator.
use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::cuda::context::Context;
use crate::cuda::fused::artifact::{Artifact, GENERATOR_VERSION};
use crate::cuda::fused::entry::FusedEntry;
use crate::cuda::fused::load::{choose_supply, configurations, load_schedules};
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::probe::FusedProbe;
use crate::cuda::fused::ptx::{self, Count};
use crate::cuda::fused::recognize::recognize;
use crate::cuda::fused::schedule;
use crate::cuda::{CudaProvider, ffi};
use crate::ops::{Add, Mul};
use crate::plan::{
    CompileOptions, Dimension, Executable, Fusion, Generation, GenerationKind, GenerationRequest,
    Generator, GeneratorIdentity, GeneratorSpec, Slot,
};
use crate::runtime::{Provider, ProviderIdentity};
use crate::{ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, TensorError};

/// Tried before the CPU generators (priorities 200 to 300); one per device index.
const PRIORITY: i32 = 400;
/// Estimate (not a measurement) of machine code the driver keeps resident per module,
/// charged on top of the PTX text against the compile byte limit.
const RESIDENT_ESTIMATE: usize = 4096;
/// Fuses chains of F32 Add and Mul into one generated kernel on a CUDA context.
///
/// At [`Runtime::compile`], a linear chain of 1 to 8 F32 `add`/`mul` nodes over at most four
/// equal-shape contiguous operands becomes one kernel, bit-identical to the ordinary kernels.
/// Any other region, dtype, layout or numerics, and any module the driver fails to load, runs
/// on the ordinary device kernels instead.
///
/// Install it after the [`CudaProvider`] it was created from. On targets without native CUDA
/// support every constructor returns [`ErrorKind::Device`].
#[derive(Clone, Debug)]
pub struct CudaFusedProvider {
    context: Arc<Context>,
    options: FusedOptions,
    probe: Option<Arc<FusedProbe>>,
    artifact: Option<Arc<Artifact>>,
    target: [u64; 2],
}

impl CudaFusedProvider {
    /// The process-local identity this provider's generator is registered under. It identifies
    /// the CUDA context.
    #[inline]
    pub fn provider_identity(&self) -> ProviderIdentity {
        ProviderIdentity::of::<Self>("1.0.0")
            .with_instance(self.context.identity.context_instance())
            .with_portable_name("train-station::cuda-fused")
    }

    /// Creates a fused provider for the context of `provider`, with default [`FusedOptions`].
    ///
    /// # Errors
    /// [`ErrorKind::Device`] if the driver fails to report the device's capability or the
    /// driver version.
    pub fn try_new(provider: &CudaProvider) -> Result<Self, TensorError> {
        let context = Arc::clone(&provider.context);
        let (mut device, mut driver) = (0, 0);

        ffi::check(
            // SAFETY: initialized output slot; the context initialized the driver.
            unsafe { ffi::cuDeviceGet(&mut device, context.ordinal) },
            "get device",
        )?;
        ffi::check(
            // SAFETY: initialized output slot.
            unsafe { ffi::cuDriverGetVersion(&mut driver) },
            "driver version",
        )?;

        let attribute = |which| -> Result<u64, TensorError> {
            let mut value = 0;
            ffi::check(
                // SAFETY: initialized output slot and a valid device handle.
                unsafe { ffi::cuDeviceGetAttribute(&mut value, which, device) },
                "query device",
            )?;
            Ok(u64::try_from(value).unwrap_or(0))
        };

        let (major, minor, sms) = (
            attribute(ffi::DEVICE_COMPUTE_CAPABILITY_MAJOR)?,
            attribute(ffi::DEVICE_COMPUTE_CAPABILITY_MINOR)?,
            attribute(ffi::DEVICE_MULTIPROCESSOR_COUNT)?,
        );
        let isa = u64::from(ptx::PTX_ISA.0 * 10 + ptx::PTX_ISA.1);

        Ok(Self {
            context,
            options: FusedOptions::default(),
            probe: None,
            artifact: None,
            target: [
                major << 48 | minor << 32 | sms,
                u64::try_from(driver).unwrap_or(0) << 32 | isa,
            ],
        })
    }

    /// Sets the launch options.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] if the block is not 128, 256, 512 or 1024, or the width is not
    /// 1, 2, 4 or 8.
    pub fn options(mut self, options: FusedOptions) -> Result<Self, TensorError> {
        if !options.valid() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "fused block is 128/256/512/1024 and width 1/2/4/8",
            ));
        }
        self.options = options;
        Ok(self)
    }

    /// Records generator requests, modules and launches in `probe`.
    #[must_use]
    pub fn with_probe(mut self, probe: Arc<FusedProbe>) -> Self {
        self.probe = Some(probe);
        self
    }

    /// Serves requests from a build-produced [`Artifact`]. When its manifest matches a request,
    /// the stored PTX goes to the driver and nothing is emitted. A request it does not serve is
    /// counted in the probe, then emitted at compile time or, when
    /// [`FusedOptions::with_runtime_emission`] is off, declined.
    ///
    /// An artifact is verified when it is built or parsed; installing it does not verify it
    /// again.
    #[must_use]
    pub fn with_artifact(mut self, artifact: Artifact) -> Self {
        self.artifact = Some(Arc::new(artifact));
        self
    }

    /// The fusion definition `(input0 + input1) * input2` over three F32 operands of this
    /// context, each of rank `rank` with runtime-sized dimensions. The generator recognizes any
    /// supported chain by structure; this is the one definition the provider publishes.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] if `rank` exceeds the fusion rank limit or the definition cannot
    /// be built.
    pub fn definition(&self, runtime: &Runtime, rank: usize) -> Result<Fusion, TensorError> {
        let mut builder = Fusion::builder(runtime);

        if rank > builder.limits().rank {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "fusion rank budget exceeded",
            ));
        }

        let dimensions: Vec<Dimension> = (0..rank)
            .map(|axis| Dimension::Runtime(axis as u32))
            .collect();
        let inputs = (0..3)
            .map(|_| {
                builder.input_dimensions((F32_DTYPE.identity(), self.context.identity), &dimensions)
            })
            .collect::<Result<Vec<Slot>, _>>()?;
        let sum = builder.operation(Add, &inputs[..2])?[0];
        let product = builder.operation(Mul, &[sum, inputs[2]])?[0];
        builder.finish(&[product])
    }

    /// Builds [`Self::definition`] for `rank` and compiles it with default compile options.
    ///
    /// # Errors
    /// The errors of [`Self::definition`] and [`Runtime::compile`].
    pub fn compile(&self, runtime: &Runtime, rank: usize) -> Result<Arc<Executable>, TensorError> {
        runtime.compile(&self.definition(runtime, rank)?, CompileOptions::new())
    }
}

impl Provider for CudaFusedProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let device = builder
            .registered_device(self.context.identity)
            .ok_or_else(|| {
                crate::cuda::error(
                    "install the CUDA provider's native context before its fused provider",
                )
            })?;

        let backend = builder.device_backend(device).and_then(|backend| {
            (backend.as_ref() as &dyn Any).downcast_ref::<crate::cuda::memory::Backend>()
        });

        if !backend.is_some_and(|backend| Arc::ptr_eq(&self.context, &backend.context)) {
            return Err(crate::cuda::error(
                "fused CUDA provider does not own the installed backend's native context",
            ));
        }

        let priority = i32::try_from(device.index())
            .ok()
            .and_then(|index| PRIORITY.checked_add(index))
            .ok_or_else(|| {
                crate::cuda::error("CUDA context count exceeds generator priority extent")
            })?;

        builder.register_generator(
            GeneratorSpec {
                identity: GeneratorIdentity {
                    name: self.context.identity.context,
                    version: GENERATOR_VERSION,
                },
                provider: self.provider_identity(),
                priority,
            },
            FusedGenerator {
                provider: self.clone(),
            },
        )
    }
}

struct FusedGenerator {
    provider: CudaFusedProvider,
}

impl FusedGenerator {
    fn decline(probe: Option<&Arc<FusedProbe>>, reason: &'static str) -> Generation {
        if let Some(probe) = probe {
            probe.declined.fetch_add(1, Ordering::Relaxed);
        }
        Generation::Declined(reason)
    }

    fn build(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        let provider = &self.provider;
        let probe = provider.probe.as_ref();

        let chain = match recognize(request.region(), provider.context.identity) {
            Ok(chain) => chain,
            Err(reason) => return Ok(Self::decline(probe, reason)),
        };

        let FusedOptions {
            block,
            width,
            graphs,
            candidates,
            timing,
            runtime_emission,
        } = provider.options;

        let count = match request.kind() {
            GenerationKind::Exact => Count::Exact(chain.elements as u64),
            GenerationKind::Shape { .. } => Count::Runtime,
        };

        let geometries = schedule::schedules((block, width), candidates);
        let supply = match choose_supply(
            (provider.artifact.as_deref(), runtime_emission),
            (&chain.nodes, count, &geometries),
            probe,
        ) {
            Ok(supply) => supply,
            Err(reason) => return Ok(Self::decline(probe, reason)),
        };

        let loaded = load_schedules(
            (&provider.context, probe),
            (&chain.nodes, count),
            (geometries, supply),
        )?;

        let nodes = chain.nodes.len() as u64;
        let (elements, operands) = (chain.elements as u64, loaded.spec.inputs() as u64);
        let traffic = (
            nodes * elements,
            (operands + 1) * 4 * elements,
            (operands + 1) * 4 * elements,
            0,
        );
        let configurations = configurations(&loaded.schedules, traffic)?;

        let entry = FusedEntry {
            bytes: loaded
                .modules
                .iter()
                .map(|module| module.ptx_len() + RESIDENT_ESTIMATE)
                .sum(),
            modules: loaded.modules,
            schedules: loaded.schedules,
            spec: loaded.spec,
            graphs,
            timing,
            configurations,
            target: provider.target,
            probe: provider.probe.clone(),
        };

        let built = request.device_native(entry)?;
        if let Some(probe) = probe {
            probe.generated.fetch_add(1, Ordering::Relaxed);
        }

        Ok(Generation::Built(built))
    }
}

impl Generator for FusedGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        if let Some(probe) = &self.provider.probe {
            probe.requests.fetch_add(1, Ordering::Relaxed);
        }

        let generation = self.build(request);
        if let (Err(error), Some(probe)) = (&generation, &self.provider.probe) {
            probe.fail(error);
        }

        generation
    }
}

#[cfg(test)]
pub(super) mod tests;
