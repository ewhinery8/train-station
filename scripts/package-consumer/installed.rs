//! Installed-package consumer test, run by `scripts/verify-package.sh` against the packaged
//! `train-station` tarball unpacked into an isolated vendor directory. Public API only.

use train_station::memory::MemoryPolicy;
use train_station::runtime::{CpuExecutionOptions, CpuThreading, DeferralPolicy};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

#[test]
fn broadcast_and_typed_errors() -> Result<(), Box<dyn std::error::Error>> {
    let column = Tensor::from_iter([1.0_f32, 2.0], &[2, 1])?;
    let row = Tensor::from_slice(&[10.0_f32, 20.0, 30.0])?;
    let output = column.add(&row)?;
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(
        output.to_vec::<f32>()?,
        [11.0, 21.0, 31.0, 12.0, 22.0, 32.0]
    );
    let wrong = Tensor::from_slice(&[1.0_f32; 4])?;
    let Err(error) = row.add(&wrong) else {
        panic!("incompatible shapes must fail");
    };
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(
        row.to_vec::<i64>()
            .expect_err("wrong observation dtype")
            .kind(),
        ErrorKind::Dtype
    );
    Ok(())
}

#[test]
fn bounded_caller_only_observes_deferred_failure() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(MemoryPolicy::bounded(8 << 20, 1 << 20)?)
        .deferral_policy(DeferralPolicy::bounded(8, 1 << 20))
        .install(BuiltinCpuProvider)?
        .build()?;
    runtime.enter(|| -> Result<(), train_station::TensorError> {
        let value = Tensor::scalar(6_i32)?;
        let zero = Tensor::scalar(0_i32)?;
        let pending = value.div_floor(&zero)?;
        assert_eq!(
            pending.eval().expect_err("deferred zero divisor").kind(),
            ErrorKind::Execution
        );
        assert_eq!(value.item::<i32>()?, 6);
        assert_eq!(value.div_floor(&Tensor::scalar(2_i32)?)?.item::<i32>()?, 3);
        Ok(())
    })?;
    Ok(())
}

// `io` is a default feature of the crate: a default consumer has it without asking for it.
#[cfg(any(feature = "default", feature = "io"))]
#[test]
fn checkpoint_round_trip() -> Result<(), Box<dyn std::error::Error>> {
    use train_station::io::{Archive, ArchiveOptions, LoadContext, save_archive};

    let runtime = train_station::default_runtime()?;
    let weights = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
    let path = std::env::current_dir()?.join("package-checkpoint.safetensors");
    save_archive(
        &path,
        &[("weights", &weights)],
        &ArchiveOptions::default().with_digests(true),
    )?;
    let mut archive = Archive::open_file(&path)?;
    let restored = archive.load(&["weights"], &LoadContext::new(&runtime))?;
    assert_eq!(restored[0].0, "weights");
    assert_eq!(restored[0].1.to_vec::<f32>()?, weights.to_vec::<f32>()?);
    drop(archive);
    std::fs::remove_file(path)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_expected_environment() -> Result<(), Box<dyn std::error::Error>> {
    use train_station::cuda::CudaProvider;

    // Choose the expectation before running; a native failure cannot become a skip.
    match std::env::var("PACKAGE_CUDA_EXPECT")?.as_str() {
        "unavailable" => {
            let error = CudaProvider::try_new(0, "package-consumer")
                .expect_err("driver must be absent on this control host");
            assert_eq!(error.kind(), ErrorKind::Device);
            assert!(
                error
                    .message()
                    .starts_with("CUDA runtime load failed: libcuda.so.1:"),
                "{error}"
            );
        }
        "native" => {
            let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
            let provider = CudaProvider::try_new(0, "package-consumer")?;
            let device = provider.install_device(&mut builder)?;
            let runtime = builder.default_device(device).build()?;
            runtime.enter(|| -> Result<(), train_station::TensorError> {
                let input = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
                let output = input.add(&input)?;
                output.eval()?;
                let host = output.to_device(runtime.cpu_device().expect("CPU provider"))?;
                assert_eq!(host.to_vec::<f32>()?, [2.0, 4.0, 6.0]);
                Ok(())
            })?;
        }
        other => panic!("unknown PACKAGE_CUDA_EXPECT: {other}"),
    }
    Ok(())
}
