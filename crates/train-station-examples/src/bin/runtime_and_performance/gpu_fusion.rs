//! You run `(activations + residual) * gate` on the GPU and do not want the sum written to device
//! memory and read back: one fused kernel computes the whole chain. For deployment you also
//! want the generated PTX (the GPU's assembly text) built ahead of time, so the serving process
//! never emits code. Needs the `cuda` feature; without a CUDA device the program says so and
//! succeeds. See `docs/performance.md#gpu-fusion`.
use std::path::Path;
use std::sync::Arc;

use train_station::cuda::fused_ptx::{Count, FusedNode, FusedOp, Operand};
use train_station::cuda::{Artifact, CudaFusedProvider, CudaProvider, FusedOptions, FusedProbe};
use train_station::plan::Executable;
use train_station::{BuiltinCpuProvider, DeviceInstance, Runtime, TensorError};
use train_station_examples::data::{Stream, bits};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

const BATCH: usize = 64;
const FEATURES: usize = 1024;

/// `(input0 + input1) * input2`: the chain `CudaFusedProvider` publishes, as the nodes of an artifact.
const CHAIN: [FusedNode; 2] = [
    FusedNode {
        op: FusedOp::Add,
        left: Operand::Input(0),
        right: Operand::Input(1),
    },
    FusedNode {
        op: FusedOp::Mul,
        left: Operand::Previous,
        right: Operand::Input(2),
    },
];

/// Step 1. Loading the driver and the NVRTC compiler happens here, at run time, so the same
/// binary starts on a machine without CUDA and reports why.
fn open_device(report: &mut Report) -> Result<Option<CudaProvider>, ExampleError> {
    say!(report, "step 1: open CUDA device 0");

    match CudaProvider::try_new(0, "gpu-fusion") {
        Ok(provider) => Ok(Some(provider)),
        Err(error) => {
            say!(report, "no CUDA device: {error}");
            Ok(None)
        }
    }
}

/// Applies the compiled chain to fresh device tensors and compares it, on the host, with the
/// same chain written as ordinary device calls.
fn equals_ordinary_calls(
    runtime: &Runtime,
    device: &DeviceInstance,
    compiled: &Arc<Executable>,
) -> Result<bool, ExampleError> {
    let mut stream = Stream::new(31);
    let mut upload =
        || -> Result<_, TensorError> { stream.normal(&[BATCH, FEATURES], 1.0)?.to_device(device) };
    let (activations, residual, gate) = (upload()?, upload()?, upload()?);

    let fused = compiled.apply(&[&activations, &residual, &gate])?;
    let ordinary = activations.add(&residual)?.mul(&gate)?;

    // Observation boundary: both results are compared on the host.
    let host = runtime
        .cpu_device()
        .ok_or_else(|| ExampleError::Check("the CPU provider is installed".into()))?;
    Ok(bits(&fused[0].to_device(host)?)? == bits(&ordinary.to_device(host)?)?)
}

/// Steps 2 and 4. Installs the fused provider, compiles the chain for rank-2 tensors and checks
/// it. With an artifact, runtime emission is forbidden, so every kernel must come from the artifact.
fn fuse_and_apply(
    report: &mut Report,
    provider: &CudaProvider,
    artifact: Option<Artifact>,
) -> Result<(), ExampleError> {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
    let device = provider.install_device(&mut builder)?;
    let probe = FusedProbe::new();
    let mut fused = CudaFusedProvider::try_new(provider)?.with_probe(Arc::clone(&probe));
    let is_deployment = artifact.is_some();

    if let Some(artifact) = artifact {
        fused = fused
            .options(FusedOptions::new().with_runtime_emission(false))?
            .with_artifact(artifact);
    }

    let runtime = builder.install(fused.clone())?.build()?;
    let equals = runtime.enter(|| -> Result<bool, ExampleError> {
        let compiled = fused.compile(&runtime, 2)?;
        equals_ordinary_calls(&runtime, &device, &compiled)
    })?;

    say!(
        report,
        "emitted {} artifact modules {} generated launches {} equals the ordinary calls: {equals}",
        probe.emitted(),
        probe.artifact_modules(),
        probe.launches()
    );
    ensure(equals, "the fused chain equals the ordinary device calls")?;
    ensure(probe.launches() > 0, "the generated kernel launched")?;
    ensure(
        !is_deployment || (probe.emitted() == 0 && probe.artifact_modules() > 0),
        "the deployment loads the artifact and emits nothing",
    )
}

/// Step 3. A build step would write these two files; the serving process reads them. `parse`
/// re-checks every module against the approved emission, so a damaged file is refused.
fn ship_artifact(report: &mut Report, directory: &Path) -> Result<Artifact, ExampleError> {
    say!(
        report,
        "step 3: build the PTX ahead of time, write it to the output directory and read it back"
    );

    let built = Artifact::build(&CHAIN, FusedOptions::new(), Count::Runtime)?;
    std::fs::create_dir_all(directory)?;
    std::fs::write(directory.join("fused.manifest"), built.manifest())?;
    std::fs::write(directory.join("fused.ptx"), built.ptx_bytes())?;

    let manifest = std::fs::read_to_string(directory.join("fused.manifest"))?;
    let ptx = std::fs::read(directory.join("fused.ptx"))?;
    let artifact = Artifact::parse(&manifest, &ptx)?;

    say!(
        report,
        "the artifact holds {} modules",
        artifact.modules().len()
    );
    Ok(artifact)
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    if let Some(provider) = open_device(&mut report)? {
        say!(
            report,
            "step 2: compile and apply the fused chain; the PTX is emitted at run time"
        );
        fuse_and_apply(&mut report, &provider, None)?;

        let artifact = ship_artifact(&mut report, &arguments.output)?;
        say!(
            report,
            "step 4: deploy from the artifact with runtime emission forbidden"
        );
        fuse_and_apply(&mut report, &provider, Some(artifact))?;

        say!(report, "artifacts: summary.txt, fused.manifest, fused.ptx");
    }

    report.finish(&arguments.output)
}
