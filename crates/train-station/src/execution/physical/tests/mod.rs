//! Raw padding bounds and actual smaller-grant dispatch diagnostics.
pub(super) mod pack;
#[cfg(feature = "parallel")]
pub(super) mod row;

use crate::F32_DTYPE;
use crate::operation::TensorSpec;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
#[test]
fn physical_padding_initializes_only_declared_pitch_and_preserves_encoding() {
    let source: Vec<_> = (0..19 * 17)
        .map(|i| if i == 0 { -0.0f32 } else { (i % 7) as f32 })
        .collect();
    let input = TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(&[19, 17], 4).unwrap(),
        CPU_DEVICE,
    );
    let physical = TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::with_offset_strides(&[19, 17], 0, &[128, 4], 4).unwrap(),
        CPU_DEVICE,
    );
    let representation = crate::plan::layout::Representation {
        spec: physical,
        bytes: 19 * 128,
        producer: None,
        first: 0,
        last: 1,
        preparation: crate::plan::layout::Preparation::Pack,
        alternatives: [0, 0, u64::MAX],
    };
    let mut aligned = vec![0xabab_ababu32; (19 * 128 + 64) / 4];
    // SAFETY: the exclusive initialized u32 backing provides F32 alignment;
    // every byte is initialized and the slice covers exactly its full extent.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast::<u8>(), aligned.len() * 4)
    };

    // SAFETY: initialized source covers the checked dense layout; destination
    // is exclusive and larger than the complete whole-row request.
    unsafe {
        super::prepare(
            (source.as_ptr().cast(), &input),
            bytes.as_mut_ptr(),
            &representation,
        );
    }

    for row in 0..19 {
        for column in 0..17 {
            let offset = row * 128 + column * 4;
            assert_eq!(
                &bytes[offset..offset + 4],
                &source[row * 17 + column].to_ne_bytes()
            );
        }
        assert!(
            bytes[row * 128 + 68..(row + 1) * 128]
                .iter()
                .all(|byte| *byte == 0)
        );
    }

    assert!(bytes[19 * 128..].iter().all(|byte| *byte == 0xab));
    bytes.fill(0xab);
    // SAFETY: same exclusive whole-row allocation, without logical writes.
    unsafe {
        super::padding(bytes.as_mut_ptr(), &representation);
    }

    for row in 0..19 {
        assert!(
            bytes[row * 128..row * 128 + 68]
                .iter()
                .all(|byte| *byte == 0xab)
        );
        assert!(
            bytes[row * 128 + 68..(row + 1) * 128]
                .iter()
                .all(|byte| *byte == 0)
        );
    }
}

#[test]
#[cfg(feature = "parallel")]
fn physical_bound_rebind_records_actual_smaller_grant() {
    use crate::kernel::{DispatchMode, FallbackReason, KernelInput, KernelOutput};
    use crate::plan::Plan;
    use crate::runtime::{CpuExecutionOptions, CpuExecutor};
    use crate::{BuiltinCpuProvider, Runtime};

    let options = CpuExecutionOptions::new().with_max_workers(4);
    let executor = std::sync::Arc::new(CpuExecutor::try_new(options.clone()).unwrap());

    let runtime = Runtime::builder()
        .cpu_execution(options)
        .cpu_executor(std::sync::Arc::clone(&executor))
        .cpu_features(crate::runtime::CpuFeatures::none())
        .dispatch_mode(DispatchMode::force_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let n = crate::kernel::ELEMENTWISE_GRAIN * 4;
    let spec = TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(&[n], 4).unwrap(),
        CPU_DEVICE,
    );

    // SAFETY: Add has no discovery or value-dependent attributes.
    let plan =
        unsafe { Plan::operation_for(&runtime, crate::ops::Add, &[spec.clone(), spec.clone()]) }
            .unwrap();
    assert_eq!(plan.configuration.workers(), 2);
    executor.set_capacity(1).unwrap();

    let left = vec![1.0f32; n];
    let right = vec![2.0f32; n];
    let mut output = vec![0.0f32; n];
    // SAFETY: initialized inputs and exclusive output cover the checked dense layout.
    let inputs = unsafe {
        [
            KernelInput::new(spec.as_borrowed(), left.as_ptr().cast(), n * 4),
            KernelInput::new(spec.as_borrowed(), right.as_ptr().cast(), n * 4),
        ]
    };
    // SAFETY: same exclusive output, alive until scoped execution joins.
    let mut outputs = unsafe {
        [KernelOutput::new(
            spec.as_borrowed(),
            output.as_mut_ptr().cast(),
            n * 4,
        )]
    };

    super::execute_bound(&runtime, &plan, (&inputs, &mut outputs)).unwrap();

    assert!(output.iter().all(|value| *value == 3.0));
    let trace = runtime.selected_paths();
    assert_eq!(trace.len(), 1);
    assert_eq!(trace[0].workers(), 1);
    assert_eq!(trace[0].fallback(), FallbackReason::SmallerGrant);
    assert_eq!(plan.configuration.workers(), 2);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct SourceAliases;

impl crate::operation::Operation for SourceAliases {
    type Attributes = ();
    type Output = (crate::Tensor, crate::Tensor);

    #[inline]
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(
        _: &(),
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<crate::operation::InferredOutputs, crate::TensorError> {
        let input = inputs[0];
        let spec = TensorSpec::new(input.dtype, input.layout.clone(), input.device);
        Ok(crate::operation::InferredOutputs::two(spec.clone(), spec))
    }

    fn key(_: &()) -> Option<crate::operation::OperationKey> {
        Some(crate::operation::OperationKey::new([]))
    }
}

// SAFETY: the kernel only returns two declared read-only aliases of its input;
// no fresh storage is advertised or written.
unsafe impl crate::kernel::Kernel for SourceAliases {
    type Attributes = ();

    fn supports(&self, _: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 2
            && signature
                .outputs
                .iter()
                .all(|output| *output == signature.inputs[0])
    }

    fn run(
        &self,
        _: &(),
        mut call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        assert!(
            call.outputs()
                .iter()
                .all(|output| output.alias_input() == Some(0))
        );
        Ok(crate::kernel::KernelOutcome::Ready)
    }
}

#[test]
fn source_fallback_releases_last_use_under_budget_pins_two_projected_aliases() {
    use crate::plan::Fusion;
    use crate::{BuiltinCpuProvider, Runtime, Tensor};

    let identity = crate::operation::OperationIdentity {
        name: "source_aliases",
        version: "1",
    };

    let mut builder = Runtime::builder()
        .memory_policy(crate::memory::MemoryPolicy::bounded(3 * 4096, 0).unwrap())
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap();
    builder
        .register_operation::<SourceAliases>(crate::operation::OperationSpec {
            identity,
            domain: crate::operation::OperationDomain::ANY,
            effects: crate::operation::EffectSet::PURE,
            failure: crate::operation::FailureBehavior::ContentFallible,
            input_arity: crate::operation::Arity::Exact(1),
            aliases: &[
                crate::operation::OutputAlias::ViewOf { input: 0 },
                crate::operation::OutputAlias::ViewOf { input: 0 },
            ],
        })
        .unwrap();
    builder
        .register_kernel(
            crate::kernel::KernelSpec {
                operation: identity,
                identity: crate::kernel::KernelIdentity {
                    name: "source_aliases",
                    version: "1",
                },
                priority: crate::kernel::DEFAULT_KERNEL_PRIORITY,
                provider: crate::runtime::ProviderIdentity::of::<SourceAliases>("1"),
            },
            SourceAliases,
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let _guard = crate::no_grad();
        let input = Tensor::full(&[1024], 2.0).unwrap();
        input.eval().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input(TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            ))
            .unwrap();
        let squared = builder
            .operation_single(crate::ops::Square, &[slot])
            .unwrap();
        let aliases = builder.operation(SourceAliases, &[squared]).unwrap();
        let fourth = builder
            .operation_single(crate::ops::Square, &aliases[..1])
            .unwrap();
        let source = builder.finish(&[aliases[0], aliases[1], fourth]).unwrap();

        let outputs = source.apply_unfused(&runtime, &[&input]).unwrap();

        for (output, expected) in outputs.iter().zip([4.0, 4.0, 16.0]) {
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![expected; 1024]);
        }
        assert_eq!(runtime.memory_diagnostics().peak_charged, 3 * 4096);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 3 * 4096);
        drop(outputs);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 4096);
    });
}

#[derive(Debug)]
struct SourceFailure(std::sync::Arc<std::sync::atomic::AtomicBool>);

// SAFETY: this test kernel fails without accessing payloads or publishing any output.
unsafe impl crate::kernel::Kernel for SourceFailure {
    type Attributes = ();

    fn supports(&self, _: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
            && signature.inputs.len() == 2
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity() && spec.device == crate::runtime::CPU_DEVICE
                })
    }

    fn run(
        &self,
        _: &(),
        _: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        Err(crate::TensorError::new(
            crate::ErrorKind::Execution,
            "first source failure",
        ))
    }
}

#[test]
fn source_fallback_releases_last_use_under_budget_preserves_prelaunch_first_error() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::ops::Sub;
    use crate::plan::{CompileOptions, Fusion};
    use crate::{BuiltinCpuProvider, Runtime, Tensor};

    let armed = Arc::new(AtomicBool::new(false));
    let mut builder = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::none())
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(1))
        .memory_policy(crate::memory::MemoryPolicy::bounded(3 * 4096, 0).unwrap())
        .packed_cache_limits(0, 0)
        .dispatch_trace_limit(64)
        .tuning(
            crate::runtime::TuningPolicy::DEFAULT.with_mode(crate::runtime::TuningMode::Disabled),
        )
        .install(BuiltinCpuProvider)
        .unwrap();

    let operation = crate::operation::OperationIdentity {
        name: "sub",
        version: "1.0.0",
    };
    builder
        .register_kernel(
            crate::kernel::KernelSpec {
                operation,
                identity: crate::kernel::KernelIdentity {
                    name: "source_failure",
                    version: "1",
                },
                priority: i32::MAX,
                provider: crate::runtime::ProviderIdentity::of::<SourceFailure>("1"),
            },
            SourceFailure(Arc::clone(&armed)),
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let _guard = crate::no_grad();
        let input = Tensor::ones(&[32, 32]).unwrap();
        input.eval().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input(TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            ))
            .unwrap();
        let product = builder
            .operation_single(crate::ops::Matmul::new(false, false), &[slot, slot])
            .unwrap();
        builder.operation_single(Sub, &[product, slot]).unwrap();
        let second = builder.operation_single(Sub, &[product, slot]).unwrap();
        let third = builder.operation_single(Sub, &[second, slot]).unwrap();
        let source = builder.finish(&[third]).unwrap();

        let artifact = runtime
            .compile(
                &source,
                CompileOptions::new().policy(crate::plan::SpecializationPolicy::Required),
            )
            .unwrap();

        assert_eq!(
            artifact.report().unwrap().variants()[0].producer(),
            crate::plan::Producer::PhysicalLayout
        );

        armed.store(true, Ordering::Relaxed);
        runtime.clear_selected_paths();
        let error = artifact.apply(&[&input]).expect_err("source fault");
        assert_eq!(error.message(), "first source failure");

        let paths = runtime.selected_paths();
        assert_eq!(
            paths.len(),
            2,
            "one matmul and the first, unreturned failing node"
        );
        assert!(paths[0].name.starts_with("matmul"));
        assert_eq!(paths[1].name, "source_failure");
        assert!(runtime.memory_diagnostics().peak_charged <= 3 * 4096);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 4096);
        assert_eq!(input.to_vec::<f32>().unwrap(), vec![1.0; 1024]);
    });
}
