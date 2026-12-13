//! Fault-injected CPU inference/supports must not bypass shared placement admission.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::kernel::{
    DispatchMode, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::Plan;
use train_station::runtime::{
    CPU_DEVICE, CpuExecutionOptions, CpuThreading, DeviceIdentity, ProviderIdentity,
};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use super::support::{FOREIGN, Fake, State};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Permissive(DeviceIdentity);

impl Operation for Permissive {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = DeviceIdentity;
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        output_device: &Self::Attributes,
        _: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::scalar(4)?,
            *output_device,
        )))
    }

    fn key(output_device: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(output_device.context().as_bytes()))
    }
}

#[derive(Debug, Default)]
struct Counts {
    supports: AtomicUsize,
    invocations: AtomicUsize,
    host_reads: AtomicUsize,
}

impl Counts {
    fn reset(&self) {
        self.supports.store(0, Ordering::SeqCst);
        self.invocations.store(0, Ordering::SeqCst);
        self.host_reads.store(0, Ordering::SeqCst);
    }

    fn assert_untouched(&self) {
        assert_eq!(self.supports.load(Ordering::SeqCst), 0);
        assert_eq!(self.invocations.load(Ordering::SeqCst), 0);
        assert_eq!(self.host_reads.load(Ordering::SeqCst), 0);
    }
}

struct PermissiveKernel(Arc<Counts>);

// SAFETY: shared CPU admission protects the host body. The injected
// supports predicate intentionally omits placement; all test operands are initialized
// host-backed scalars, including the fake device, so a broken guard is safe to detect.
unsafe impl Kernel for PermissiveKernel {
    type Attributes = DeviceIdentity;

    fn supports(&self, _: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        self.0.supports.fetch_add(1, Ordering::SeqCst);
        signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| spec.dtype == F32_DTYPE.identity() && spec.layout.numel() == 1)
    }

    fn run(
        &self,
        _: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        self.0.invocations.fetch_add(1, Ordering::SeqCst);
        let mut sum = 0.0f32;

        for input in call.inputs() {
            self.0.host_reads.fetch_add(1, Ordering::SeqCst);
            // SAFETY: the fixture only supplies initialized, offset-zero F32 scalars
            // with live host backing. Shared CPU admission must reject foreign specs.
            sum += unsafe { input.as_ptr().cast::<f32>().read_unaligned() };
        }

        // SAFETY: one fresh scalar output, exclusively borrowed and fully initialized.
        unsafe {
            call.outputs()[0]
                .as_mut_ptr()
                .cast::<f32>()
                .write_unaligned(sum)
        };

        Ok(KernelOutcome::Ready)
    }
}

fn runtime(
    contract: (OperationIdentity, Arity),
    mode: DispatchMode,
) -> (
    Runtime,
    train_station::DeviceInstance,
    Arc<Counts>,
    Arc<State>,
) {
    let counts = Arc::new(Counts::default());
    let state = Arc::new(State::default());

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(mode);
    builder.register_dtype(F32_DTYPE).unwrap();
    builder.register_device(CPU_DEVICE).unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
        .unwrap();

    builder
        .register_operation::<Permissive>(OperationSpec {
            identity: contract.0,
            domain: OperationDomain::ANY,
            input_arity: contract.1,
            failure: FailureBehavior::ContentTotal,
            aliases: &[OutputAlias::Fresh],
            effects: EffectSet::PURE,
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: contract.0,
                identity: KernelIdentity {
                    name: "permissive-cpu",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<PermissiveKernel>("1.0.0"),
            },
            PermissiveKernel(Arc::clone(&counts)),
        )
        .unwrap();

    (builder.build().unwrap(), device, counts, state)
}

#[test]
fn every_cpu_operation_refuses_foreign_inputs_before_host_access() {
    let builtin = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let contracts: Vec<_> = builtin
        .catalog()
        .operations()
        .iter()
        .map(|operation| (operation.identity(), operation.input_arity()))
        .collect();

    assert!(!contracts.is_empty());
    drop(builtin);

    let mut checked_positions = 0;
    for contract in contracts {
        // Replace inference and supports for each registered identity/arity, so an
        // operation's own device refusal cannot hide a missing eligibility guard.
        let minimum = match contract.1 {
            Arity::Exact(count) | Arity::AtLeast(count) => count as usize,
        };

        if minimum == 0 {
            continue;
        }

        let maximum = minimum
            + if matches!(contract.1, Arity::AtLeast(_)) {
                2
            } else {
                0
            };

        for mode in [
            DispatchMode::Automatic,
            DispatchMode::force("permissive-cpu", "1"),
        ] {
            let (runtime, device, counts, state) = runtime(contract, mode);
            runtime.enter(|| {
                let cpu = Tensor::from_iter([2.0f32], &[]).unwrap();
                let foreign = cpu.to_device(&device).unwrap();

                for count in minimum..=maximum {
                    let mut inputs = vec![&cpu; count];
                    let positive = inputs[0]
                        .apply_inputs(Permissive(CPU_DEVICE), &inputs[1..])
                        .unwrap();

                    assert_eq!(positive.to_vec::<f32>().unwrap(), [2.0 * count as f32]);
                    assert!(counts.invocations.load(Ordering::SeqCst) > 0);

                    counts.reset();
                    let copies = state.launches.load(Ordering::SeqCst);

                    for position in 0..count {
                        inputs[position] = &foreign;

                        let error = inputs[0]
                            .apply_inputs(Permissive(CPU_DEVICE), &inputs[1..])
                            .and_then(|output| output.eval().map(|_| ()))
                            .unwrap_err();

                        assert_eq!(
                            error.kind(),
                            ErrorKind::Device,
                            "{:?}, input {position}: {error}",
                            contract.0
                        );
                        assert!(error.message().contains(contract.0.name), "{error}");
                        counts.assert_untouched();
                        assert_eq!(state.launches.load(Ordering::SeqCst), copies);

                        inputs[position] = &cpu;
                        checked_positions += 1;
                    }
                }
            });
        }
    }

    assert!(checked_positions > 0);
}

#[test]
fn cpu_eligibility_rejects_foreign_outputs_and_preserves_host_selection() {
    for mode in [
        DispatchMode::Automatic,
        DispatchMode::force("permissive-cpu", "1"),
    ] {
        let identity = OperationIdentity {
            name: "permissive-output",
            version: "1",
        };
        let (runtime, _, counts, _) = runtime((identity, Arity::Exact(1)), mode);
        runtime.enter(|| {
            let input = Tensor::from_iter([3.0f32], &[]).unwrap();
            let spec = TensorSpec::new(F32_DTYPE.identity(), input.layout().clone(), CPU_DEVICE);

            // SAFETY: the fixture has no discovery, effects or unresolved attributes.
            let error =
                unsafe { Plan::operation_for(&runtime, Permissive(FOREIGN), &[spec]) }.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Device);
            counts.assert_untouched();

            let output = input.apply(Permissive(CPU_DEVICE)).unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), [3.0]);
            assert_eq!(counts.invocations.load(Ordering::SeqCst), 1);
            assert_eq!(counts.host_reads.load(Ordering::SeqCst), 1);
        });
    }
}
