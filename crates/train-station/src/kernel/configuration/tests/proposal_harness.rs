//! Runs a selected kernel on raw buffers under an exact configuration, the way
//! dispatch binds it, so every proposal can be compared bit for bit.

use std::any::Any;
use std::sync::Arc;

use super::super::*;
use crate::dtype::F32_DTYPE;
use crate::kernel::{KernelCall, KernelDescriptor, KernelInput, KernelOutput, select_kernel};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, Numerics, Operation, TensorSpec};
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, BuiltinCpuProvider, CPU_DEVICE, CpuExecutionOptions,
    CpuExecutor, PlacementPreference, Runtime,
};

/// A runtime on a private executor sized to the largest team the tests run.
pub(in super::super) struct Rig {
    runtime: Runtime,
    granted: u32,
}

impl Rig {
    /// Reserves up to `workers` private workers, no more than the CPUs this process may use,
    /// halving the request while the process budget cannot hold it, and records the team
    /// admission really grants.
    pub(in super::super) fn new(workers: u32) -> Self {
        let cpus = std::thread::available_parallelism().map_or(1, |count| count.get() as u32);
        let mut want = workers.clamp(1, cpus.max(1));
        let (executor, options) = loop {
            let options = CpuExecutionOptions::new()
                .with_placement(PlacementPreference::Logical)
                .with_max_workers(want);
            match CpuExecutor::isolated(options.clone()) {
                Ok(executor) => break (Arc::new(executor), options),
                Err(error) => assert!(want > 1, "no executor: {error}"),
            }
            want /= 2;
        };

        let runtime = Runtime::builder()
            .cpu_executor(executor)
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .build()
            .expect("runtime");

        let limit = runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client());
        let request =
            AdmissionRequest::new(runtime.cpu_client(), limit, AdmissionPriority::Production);
        let granted = runtime
            .cpu_executor()
            .scoped_with(request, |grant| grant.team_size())
            .expect("probe grant") as u32;

        Self { runtime, granted }
    }

    /// Largest team the client is actually granted.
    pub(in super::super) fn limit(&self) -> u32 {
        self.granted
    }
}

/// One operation over fixed f32 inputs.
pub(in super::super) struct Subject<'a, O: Operation> {
    rig: &'a Rig,
    operation: &'a O,
    layouts: Vec<Layout>,
    buffers: Vec<Vec<f32>>,
    output: Layout,
}

/// Bits of an output that was never written.
const POISON: u32 = 0x7fc0_dead;

impl<'a, O: Operation> Subject<'a, O> {
    /// `inputs` are `(shape, values)`; values repeat to fill the shape.
    pub(in super::super) fn new(
        rig: &'a Rig,
        operation: &'a O,
        inputs: &[(&[usize], &[f32])],
    ) -> Self {
        let layouts: Vec<Layout> = inputs
            .iter()
            .map(|(shape, _)| Layout::from_shape(shape, 4).expect("layout"))
            .collect();

        let buffers = layouts
            .iter()
            .zip(inputs)
            .map(|(layout, (_, values))| {
                values
                    .iter()
                    .copied()
                    .cycle()
                    .take(layout.numel())
                    .collect()
            })
            .collect();

        let specs: Vec<_> = layouts
            .iter()
            .map(|layout| TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE))
            .collect();

        let InferredOutputs::One(output) = O::infer(operation.attributes(), &specs).expect("infer")
        else {
            panic!("one output");
        };

        Self {
            rig,
            operation,
            layouts,
            buffers,
            output: output.layout,
        }
    }

    /// Calls `body` with the seed query, the selected kernel and its incumbent.
    pub(in super::super) fn select<R>(&self, body: impl FnOnce(&Selection<'_, O>) -> R) -> R {
        let runtime = &self.rig.runtime;
        let hardware = runtime.cpu_hardware();

        let inputs: Vec<_> = self
            .layouts
            .iter()
            .map(|layout| TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE))
            .collect();
        let outputs = [TensorSpec::new(
            F32_DTYPE.identity(),
            &self.output,
            CPU_DEVICE,
        )];

        let signature = KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        };
        let query = ConfigurationQuery::new(signature, Some(&hardware), self.rig.limit());

        let id = runtime
            .catalog()
            .operation_for::<O>()
            .expect("registered operation")
            .id();
        let attributes: &dyn Any = self.operation.attributes();
        let selected = select_kernel(runtime.catalog(), (id, attributes), query).expect("select");

        body(&Selection {
            subject: self,
            query,
            kernel: selected.kernel,
            incumbent: selected.configuration,
            attributes,
        })
    }
}

/// A kernel chosen by the analytical seed, ready to enumerate and run.
pub(in super::super) struct Selection<'a, O: Operation> {
    subject: &'a Subject<'a, O>,
    pub(in super::super) query: ConfigurationQuery<'a>,
    pub(in super::super) kernel: &'a KernelDescriptor,
    pub(in super::super) incumbent: KernelConfiguration,
    attributes: &'a dyn Any,
}

impl<O: Operation> Selection<'_, O> {
    /// Every proposal page in order, with the number of pages and the largest page.
    pub(in super::super) fn proposals(
        &self,
        classes: WorkerClasses,
        team_bytes_kib: u32,
    ) -> (Vec<KernelConfiguration>, usize, usize) {
        let mut all = Vec::new();
        let mut largest = 0;

        for page in 0..=u8::MAX {
            let query = self
                .query
                .proposing(page)
                .with_classes(classes)
                .with_team_bytes_kib(team_bytes_kib);
            let set = self.kernel.configurations(self.attributes, query);
            largest = largest.max(set.len());
            all.extend_from_slice(set.as_slice());

            if set.omitted() == 0 {
                return (all, usize::from(page) + 1, largest);
            }
        }

        panic!("proposals never ended");
    }

    /// Output bits after running `configuration` the way dispatch binds it.
    pub(in super::super) fn run(&self, configuration: KernelConfiguration) -> Vec<u32> {
        let subject = self.subject;
        let runtime = &subject.rig.runtime;
        let mut output = vec![POISON; subject.output.numel().max(1)];

        let inputs: Vec<_> = subject
            .layouts
            .iter()
            .zip(&subject.buffers)
            .map(|(layout, buffer)| {
                let spec = TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE);
                // SAFETY: the buffer holds `numel` initialized f32 values at offset zero.
                unsafe { KernelInput::new(spec, buffer.as_ptr().cast(), buffer.len() * 4) }
            })
            .collect();

        let workers = configuration.workers() as usize;
        let client = runtime.cpu_client();
        let request = AdmissionRequest::new(client, workers, AdmissionPriority::Production);

        runtime
            .cpu_executor()
            .scoped_with(request, |grant| {
                let exact = grant.exact_team(client, workers)?;
                exact.bind(configuration.resources());

                let spec = TensorSpec::new(F32_DTYPE.identity(), &subject.output, CPU_DEVICE);
                // SAFETY: `output` is exclusive, f32-aligned and covers the layout.
                let mut outputs = [unsafe {
                    KernelOutput::new(spec, output.as_mut_ptr().cast(), output.len() * 4)
                }];

                let call = KernelCall::new(&inputs, &mut outputs, Numerics::STRICT)
                    .with_cpu_features(runtime.cpu_features())
                    .on_executor(runtime.cpu_executor())
                    .for_client(client)
                    .with_grant(&exact)
                    .with_configuration(configuration)
                    .with_pool(runtime.pool())
                    .with_device(runtime.cpu_device().copied().expect("cpu device"));

                self.kernel.run(self.attributes, call)
            })
            .expect("scope")
            .expect("kernel run");

        output
    }
}

/// The poison pattern, to prove a run overwrote every element.
pub(in super::super) const fn poison() -> u32 {
    POISON
}

/// Exercise all actual registered configurations of a multi-output operation,
/// including heterogeneous auxiliary dtypes, under the existing exact-team owner.
/// This extends the same poison/bitwise harness used by single-output kernels.
#[allow(clippy::print_stdout)] // configuration evidence in an explicit --nocapture run
pub(crate) fn verify_multi_output<O: Operation>(
    runtime: &Runtime,
    operation: &O,
    tensors: &[crate::Tensor],
) -> usize {
    use crate::execution::Value;
    use crate::ops::shared::adjoint::schedule::checkout_dense;

    let leases: Vec<_> = tensors
        .iter()
        .map(|tensor| Value::realize(tensor.value()).expect("input"))
        .collect();

    let inputs: Vec<_> = tensors
        .iter()
        .map(|tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout(),
                tensor.device().identity(),
            )
        })
        .collect();
    let inferred = O::infer(operation.attributes(), &inputs)
        .expect("infer")
        .into_consist();
    let outputs: Vec<_> = inferred
        .as_ref()
        .iter()
        .map(TensorSpec::as_borrowed)
        .collect();

    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let operation_id = runtime
        .catalog()
        .operation_for::<O>()
        .expect("operation")
        .id();

    let hardware = runtime.cpu_hardware();
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .clamp(1, 4);
    let request = AdmissionRequest::new(runtime.cpu_client(), limit, AdmissionPriority::Production);
    let limit = runtime
        .cpu_executor()
        .scoped_with(request, |grant| grant.team_size())
        .expect("probe grant") as u32;
    let query = ConfigurationQuery::new(signature, Some(&hardware), limit);

    let raw_inputs: Vec<_> = inputs
        .iter()
        .copied()
        .zip(&leases)
        .map(|(spec, lease)| {
            // SAFETY: each input lease covers its validated live layout and dtype.
            unsafe { KernelInput::new(spec, lease.as_ptr(), lease.capacity()) }
        })
        .collect();

    let mut reference: Option<Vec<Vec<u8>>> = None;
    let mut count = 0;

    for kernel in runtime
        .catalog()
        .kernels()
        .iter()
        .filter(|kernel| kernel.operation_id() == operation_id)
    {
        if !kernel.features_enabled(runtime.catalog().disabled_kernel_features())
            || !kernel.supports(operation.attributes(), signature)
        {
            continue;
        }

        let mut configurations = kernel
            .configurations(operation.attributes(), query)
            .as_slice()
            .to_vec();

        for page in 0..=u8::MAX {
            let proposed = kernel.configurations(operation.attributes(), query.proposing(page));
            for &candidate in proposed.as_slice() {
                if !configurations.contains(&candidate) {
                    configurations.push(candidate);
                }
            }

            if proposed.omitted() == 0 {
                break;
            }
            assert_ne!(page, u8::MAX, "finite proposal enumeration");
        }

        for configuration in configurations {
            println!(
                "actual kernel={} configuration={} workers={} isa={:?} tail={:?} input_shape={:?}",
                kernel.identity().name,
                configuration.identity().name(),
                configuration.workers(),
                configuration.isa(),
                configuration.tail(),
                inputs.first().map(TensorSpec::shape)
            );

            let mut checkouts: Vec<_> = outputs
                .iter()
                .map(|spec| {
                    let dtype = runtime.catalog().lookup_dtype(spec.dtype).expect("dtype");
                    let mut checked =
                        checkout_dense(runtime, spec.shape(), dtype).expect("checkout");
                    let bytes = checked
                        .layout
                        .checkout_bytes(runtime.dtype(dtype).expect("dtype").width());

                    // SAFETY: exclusively owned checkout covers all bytes initialized to poison.
                    unsafe { std::ptr::write_bytes(checked.allocation.as_mut_ptr(), 0xa5, bytes) };

                    checked
                })
                .collect();

            let request = AdmissionRequest::new(
                runtime.cpu_client(),
                configuration.workers() as usize,
                AdmissionPriority::Production,
            );

            runtime
                .cpu_executor()
                .scoped_with(request, |grant| {
                    let exact =
                        grant.exact_team(runtime.cpu_client(), configuration.workers() as usize)?;
                    exact.bind(configuration.resources());

                    let mut raw_outputs: Vec<_> = outputs
                        .iter()
                        .copied()
                        .zip(&mut checkouts)
                        .map(|(spec, checked)| {
                            // SAFETY: the exclusive checkout covers this dense output spec.
                            unsafe {
                                KernelOutput::new(
                                    spec,
                                    checked.allocation.as_mut_ptr(),
                                    checked.allocation.capacity(),
                                )
                            }
                        })
                        .collect();

                    kernel.run(
                        operation.attributes(),
                        KernelCall::new(&raw_inputs, &mut raw_outputs, Numerics::STRICT)
                            .with_cpu_features(runtime.cpu_features())
                            .on_executor(runtime.cpu_executor())
                            .for_client(runtime.cpu_client())
                            .with_grant(&exact)
                            .with_configuration(configuration)
                            .with_pool(runtime.pool())
                            .with_device(runtime.cpu_device().copied().expect("CPU")),
                    )
                })
                .expect("admission")
                .expect("kernel");

            let bits: Vec<Vec<u8>> = checkouts
                .iter()
                .zip(&outputs)
                .map(|(checked, spec)| {
                    let dtype = runtime.catalog().lookup_dtype(spec.dtype).expect("dtype");
                    let bytes = checked
                        .layout
                        .checkout_bytes(runtime.dtype(dtype).expect("dtype").width());

                    // SAFETY: successful joined kernel initialized each logical dense output.
                    let bits = unsafe {
                        std::slice::from_raw_parts(checked.allocation.as_ptr(), bytes).to_vec()
                    };

                    let width = runtime.dtype(dtype).expect("dtype").width();
                    assert!(
                        bits.chunks_exact(width)
                            .all(|element| element.iter().any(|&byte| byte != 0xa5)),
                        "kernel left a poison output element"
                    );

                    bits
                })
                .collect();

            if let Some(reference) = &reference {
                assert_eq!(
                    &bits,
                    reference,
                    "{} {:?}",
                    kernel.identity().name,
                    configuration
                );
            } else {
                reference = Some(bits);
            }

            count += 1;
        }
    }

    assert!(count > 0, "at least one configured kernel ran");
    println!(
        "{}: {count} actual configurations, granted limit {limit}",
        runtime
            .catalog()
            .operation_for::<O>()
            .expect("operation")
            .identity()
            .name
    );

    count
}
