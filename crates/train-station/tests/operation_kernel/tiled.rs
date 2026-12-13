//! Public typed tile authoring, conservative decline and post-start failure.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use train_station::kernel::{TileCall, TileFailure, TileImplementation};
use train_station::runtime::CpuExecutionOptions;

use super::*;

const SHIFT: OperationIdentity = OperationIdentity {
    name: "downstream_shift",
    version: "1",
};
const FOREIGN_CPU: train_station::runtime::DeviceIdentity =
    (CPU_DEVICE).with_context("tile-other-host-context");
#[derive(Clone)]
struct Shift {
    foreign: bool,
    decline: bool,
    reenter: bool,
    calls: Arc<[AtomicUsize; 3]>,
}

impl Operation for Shift {
    type Attributes = Self;
    type Output = Tensor;
    fn attributes(&self) -> &Self {
        self
    }

    fn infer(
        attributes: &Self,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::one(TensorSpec::new(
            inputs[0].dtype,
            Layout::from_shape(inputs[0].shape(), 4)?,
            if attributes.foreign {
                FOREIGN_CPU
            } else {
                inputs[0].device
            },
        )))
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        if attributes.reenter {
            REENTRY.with(|state| state.borrow_mut().events.push("key"));
            // Selection can call key again while eval is running. Attempt the
            // observation once, without retaining a TLS borrow across callbacks.
            let root = REENTRY.with(|state| state.borrow_mut().root.take());
            if let Some(root) = root {
                let result = root.eval().map(|_| ());
                REENTRY.with(|state| {
                    let mut state = state.borrow_mut();
                    state
                        .events
                        .push(if result.is_ok() { "ready" } else { "rejected" });
                    state.result = Some(result);
                });
            }
        }

        Some(OperationKey::new([
            u8::from(attributes.decline),
            u8::from(attributes.reenter),
            u8::from(attributes.foreign),
        ]))
    }
}

struct ShiftKernel;
// SAFETY: metadata requires equal initialized packed F32 spans and exclusive
// native output. Both callbacks apply one rounded add and report the first -999.
unsafe impl Kernel for ShiftKernel {
    type Attributes = Shift;
    const CPU_ONLY: bool = false;
    const TILE: Option<TileImplementation<Shift>> = Some(TileImplementation {
        supports: |attributes, signature| !attributes.decline && eligible(signature),
        run: tile,
        pair: None,
    });
    fn supports(&self, _: &Shift, signature: KernelSignature<'_>) -> bool {
        eligible(signature)
    }

    fn configurations(
        &self,
        attributes: &Shift,
        query: train_station::kernel::ConfigurationQuery<'_>,
    ) -> train_station::kernel::ConfigurationSet {
        attributes.calls[2].store(
            query
                .hardware()
                .map_or(usize::MAX, |hardware| hardware.epoch() as usize),
            Ordering::Relaxed,
        );
        train_station::kernel::ConfigurationSet::EMPTY
    }

    fn run(
        &self,
        attributes: &Shift,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if attributes.reenter {
            REENTRY.with(|state| state.borrow_mut().events.push("run"));
        }

        attributes.calls[0].fetch_add(1, Ordering::Relaxed);
        let source = call.inputs()[0];

        for index in 0..source.spec().layout.numel() {
            // SAFETY: eligible proves initialized native packed input and an
            // exclusive output allocation; offsets are aligned and in bounds.
            unsafe {
                let input = source
                    .as_ptr()
                    .add(source.spec().layout.byte_offset())
                    .cast::<f32>()
                    .add(index)
                    .read();
                if input == -999.0 {
                    return Err(TensorError::new(
                        ErrorKind::Execution,
                        format!("custom sentinel at index {index}"),
                    ));
                }
                call.outputs()[0]
                    .as_mut_ptr()
                    .cast::<f32>()
                    .add(index)
                    .write(input + 0.5);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn eligible(signature: KernelSignature<'_>) -> bool {
    signature.inputs.len() == 1
        && signature.outputs.len() == 1
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                spec.dtype == train_station::F32_DTYPE.identity()
                    && (spec.device == CPU_DEVICE || spec.device == FOREIGN_CPU)
                    && spec.layout.is_contiguous()
                    && spec.layout.byte_offset() == 0
                    && spec.layout.element_stride() == 4
                    && spec.shape() == signature.outputs[0].shape()
            })
}

fn tile(attributes: &Shift, call: TileCall<'_>) -> Result<(), TileFailure> {
    attributes.calls[1].fetch_add(1, Ordering::Relaxed);
    assert!(call.configuration().workers() <= 4);
    let (inputs, output, _) = call.into_parts();

    for (index, (input, output)) in inputs[0].iter().zip(output).enumerate() {
        if *input == -999.0 {
            return Err(TileFailure {
                index,
                label: "custom sentinel",
            });
        }
        output.write(*input + 0.5);
    }

    Ok(())
}

struct TileProvider;
impl Provider for TileProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_operation::<Shift>(OperationSpec {
            identity: SHIFT,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            KernelSpec {
                operation: SHIFT,
                identity: KernelIdentity {
                    name: "downstream_block",
                    version: "1",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider: ProviderIdentity::of::<Self>("1"),
            },
            ShiftKernel,
        )
    }
}

#[test]
fn external_tile_registration_decline_and_failure_do_not_replay() {
    for decline in [false, true] {
        for fail in [false, true] {
            let mut expected = None;
            for enabled in [false, true] {
                let calls = shift_calls();
                let runtime = shift_runtime(enabled);

                runtime.enter(|| {
                    let mut data = vec![1.0f32; 1025];
                    if fail {
                        data[1024] = 999.0;
                    }
                    let x = Tensor::from_slice(&data).unwrap();

                    let output = x
                        .neg()
                        .unwrap()
                        .apply(Shift {
                            decline,
                            reenter: false,
                            foreign: false,
                            calls: Arc::clone(&calls),
                        })
                        .unwrap()
                        .neg()
                        .unwrap();

                    let output = if enabled {
                        let artifact = output.executable().unwrap();
                        assert!(
                            runtime.selected_paths().is_empty(),
                            "metadata must not execute"
                        );
                        if decline {
                            assert!(artifact.plan().fusion().is_none());
                            assert_eq!(artifact.plan().operation_count(), 1);
                            output
                        } else {
                            assert_eq!(artifact.plan().operation_count(), 3);
                            artifact.run(&runtime, &[&x]).unwrap().remove(0)
                        }
                    } else {
                        output
                    };

                    let actual = output
                        .to_vec::<f32>()
                        .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                        .map_err(|error| (error.kind(), error.to_string()));

                    if let Some(expected) = &expected {
                        assert_eq!(&actual, expected);
                    } else {
                        expected = Some(actual.clone());
                    }

                    let before = calls[1].load(Ordering::Relaxed);
                    assert_eq!(
                        output
                            .to_vec::<f32>()
                            .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                            .map_err(|error| (error.kind(), error.to_string())),
                        actual
                    );
                    assert_eq!(calls[1].load(Ordering::Relaxed), before);

                    if enabled && !decline {
                        assert_eq!(calls[0].load(Ordering::Relaxed), 0);
                        let paths = runtime.selected_paths();
                        let path = paths
                            .iter()
                            .find(|path| path.name == "interpreted_tile")
                            .unwrap();
                        assert_eq!(before, 1025usize.div_ceil(usize::from(path.tile_n())));
                    } else {
                        assert_eq!(calls[0].load(Ordering::Relaxed), 1);
                        assert_eq!(before, 0);
                    }
                });
            }
        }
    }
}

fn shift_calls() -> Arc<[AtomicUsize; 3]> {
    Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)))
}

fn shift_runtime(fusion: bool) -> Runtime {
    Runtime::builder()
        .fusion(fusion)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(TileProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[derive(Default)]
struct Reentry {
    root: Option<Tensor>,
    result: Option<Result<(), TensorError>>,
    events: Vec<&'static str>,
}

thread_local! {
    static REENTRY: std::cell::RefCell<Reentry> = const {
        std::cell::RefCell::new(Reentry { root: None, result: None, events: Vec::new() })
    };
}

#[test]
fn metadata_callback_realization_does_not_resurrect_or_replay_the_region() {
    let calls = shift_calls();
    let runtime = shift_runtime(true);
    runtime.enter(|| {
        let x = Tensor::ones(&[262145]).unwrap();
        let output = x
            .neg()
            .unwrap()
            .apply(Shift {
                decline: false,
                reenter: true,
                foreign: false,
                calls: Arc::clone(&calls),
            })
            .unwrap()
            .neg()
            .unwrap();

        REENTRY.with(|state| state.borrow_mut().root = Some(output.clone()));
        // Explicit discovery avoids automatic capture's host-cache-size policy.
        assert_eq!(
            output.executable().unwrap_err().kind(),
            ErrorKind::Execution
        );

        let state = REENTRY.with(|state| state.take());
        assert!(state.result.unwrap().is_ok());
        assert_eq!(state.events, ["key", "key", "run", "ready"]);
        assert_eq!(output.to_vec::<f32>().unwrap(), vec![0.5; 262145]);
        assert_eq!(output.to_vec::<f32>().unwrap(), vec![0.5; 262145]);
        assert!(REENTRY.with(|state| state.borrow().events.is_empty()));
        assert_eq!(calls[0].load(Ordering::Relaxed), 1);
        assert_eq!(calls[1].load(Ordering::Relaxed), 0);
    });
}

#[test]
fn metadata_callback_reentry_rejects_publication_and_does_not_replay() {
    let calls = shift_calls();
    let runtime = shift_runtime(false);
    runtime.enter(|| {
        let output = Tensor::ones(&[1])
            .unwrap()
            .apply(Shift {
                decline: false,
                reenter: true,
                foreign: false,
                calls: Arc::clone(&calls),
            })
            .unwrap();

        REENTRY.with(|state| state.borrow_mut().root = Some(output.clone()));
        let error = output.to_vec::<f32>().unwrap_err();

        let state = REENTRY.with(|state| state.take());
        let inner = state.result.unwrap().unwrap_err();
        assert_eq!(inner.kind(), ErrorKind::Execution);
        assert_eq!(inner.message(), "reentrant realize");
        assert_eq!(state.events, ["key", "rejected"]);

        for error in [error, output.to_vec::<f32>().unwrap_err()] {
            assert_eq!(error.kind(), inner.kind());
            assert_eq!(error.message(), inner.message());
        }

        assert!(REENTRY.with(|state| state.borrow().events.is_empty()));
        assert_eq!(calls[0].load(Ordering::Relaxed), 0);
        assert_eq!(calls[1].load(Ordering::Relaxed), 0);
    });
}

#[test]
fn retained_tile_refresh_before_eval_reselects_the_complete_source() {
    for evaluate_first in [false, true] {
        let calls = shift_calls();
        let options = CpuExecutionOptions::new().with_max_workers(1);
        let executor =
            Arc::new(train_station::runtime::CpuExecutor::isolated(options.clone()).unwrap());

        let runtime = Runtime::builder()
            .cpu_execution(options)
            .cpu_executor(Arc::clone(&executor))
            .dispatch_trace_limit(16)
            .install(BuiltinCpuProvider)
            .unwrap()
            .install(TileProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let x = Tensor::from_slice(&vec![1.0f32; 1025]).unwrap();
            let source = x
                .neg()
                .unwrap()
                .apply(Shift {
                    decline: false,
                    reenter: false,
                    foreign: false,
                    calls: Arc::clone(&calls),
                })
                .unwrap()
                .neg()
                .unwrap();

            let executable = source.executable().unwrap();
            assert_eq!(executable.plan().operation_count(), 3);
            let replay = executable.run(&runtime, &[&x]).unwrap();

            executor.refresh_topology().unwrap();
            assert_ne!(
                executable.plan().hardware_epoch(),
                executor.hardware().epoch()
            );

            calls[2].store(usize::MAX, Ordering::Relaxed);
            runtime.clear_selected_paths();

            // Reading an already evaluated replay must not execute the source again.
            if evaluate_first {
                replay[0].eval().unwrap();
            }

            assert_eq!(replay[0].to_vec::<f32>().unwrap(), vec![0.5; 1025]);
            assert_eq!(calls[0].load(Ordering::Relaxed), 1);
            assert_eq!(calls[1].load(Ordering::Relaxed), 0);
            assert_eq!(
                calls[2].load(Ordering::Relaxed),
                executor.hardware().epoch() as usize
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .all(|path| path.name != "interpreted_tile")
            );
        });
    }
}

#[test]
fn native_tile_context_boundary_keeps_individual_leases() {
    for foreign in [false, true] {
        let calls = shift_calls();
        let mut builder = Runtime::builder();
        builder.register_device(FOREIGN_CPU).unwrap();

        let runtime = builder
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .dispatch_trace_limit(8)
            .install(BuiltinCpuProvider)
            .unwrap()
            .install(TileProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let input = Tensor::from_slice(&vec![1.0f32; 65537]).unwrap();
            let source = input
                .apply(Shift {
                    decline: false,
                    reenter: false,
                    foreign,
                    calls: Arc::clone(&calls),
                })
                .unwrap()
                .apply(Shift {
                    decline: false,
                    reenter: false,
                    foreign: false,
                    calls: Arc::clone(&calls),
                })
                .unwrap();

            let artifact = source.executable().unwrap();
            assert_eq!(
                artifact.plan().operation_count(),
                if foreign { 1 } else { 2 }
            );
            assert_eq!(artifact.plan().tiled_configurations().is_empty(), foreign);

            let output = if foreign {
                source
            } else {
                artifact.run(&runtime, &[&input]).unwrap().remove(0)
            };

            assert_eq!(
                output.device().identity(),
                if foreign { FOREIGN_CPU } else { CPU_DEVICE }
            );
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![2.0; 65537]);
            assert_eq!(
                calls[0].load(Ordering::Relaxed),
                if foreign { 2 } else { 0 }
            );
            assert_eq!(calls[1].load(Ordering::Relaxed) == 0, foreign);
            assert_eq!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "interpreted_tile"),
                !foreign
            );
        });
    }
}
