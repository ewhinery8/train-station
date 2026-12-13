//! Effect order and metadata preflight through source and compiled fallback paths.
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use train_station::operation::TensorSpec;
use train_station::ops::{Add, DivFloor, Remainder, Sqrt};
use train_station::plan::{CompileOptions, Dimension, Executable, Fusion, SpecializationPolicy};
use train_station::runtime::CPU_DEVICE;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use crate::{Unknown, bits, runtime_builder, unknown};

/// Test-owned record shared with the registered callback kernel.
#[derive(Debug, Default)]
pub(super) struct CallLog {
    len: AtomicUsize,
    slots: [AtomicU32; 8],
}

impl CallLog {
    pub(super) fn push(&self, ordinal: u32) {
        let slot = self.len.fetch_add(1, Ordering::Relaxed);

        self.slots[slot].store(ordinal, Ordering::Relaxed);
    }

    fn clear(&self) {
        self.len.store(0, Ordering::Relaxed);
    }

    fn snapshot(&self) -> Vec<u32> {
        self.slots[..self.len.load(Ordering::Relaxed)]
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
enum Application<'a> {
    Source(&'a Fusion),
    Automatic(&'a Fusion),
    Compiled(&'a Arc<Executable>),
}

impl Application<'_> {
    fn run(&self, runtime: &Runtime, inputs: &[&Tensor]) -> Result<Vec<Tensor>, TensorError> {
        match self {
            Self::Source(fusion) => fusion.apply_unfused(runtime, inputs),
            Self::Automatic(fusion) => fusion.apply(runtime, inputs),
            Self::Compiled(executable) => executable.apply(inputs),
        }
    }
}

#[test]
fn effects_are_ordered_unused_nodes_run_and_shape_errors_precede_effects() {
    let callbacks = Arc::new(CallLog::default());
    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    unknown(&mut builder, Some(Arc::clone(&callbacks))).unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, -1.0]).unwrap();
        let wrong = Tensor::from_slice(&[1.0f32; 3]).unwrap();
        for project_sqrt in [true, false] {
            callbacks.clear();
            let mut builder = Fusion::builder(&runtime);
            let x = builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
                .unwrap();
            let y = builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(1)])
                .unwrap();
            builder.operation(Unknown(1), &[x]).unwrap();
            let sum = builder.operation(Add, &[x, y]).unwrap()[0];
            builder.operation(Unknown(2), &[sum]).unwrap();
            let root = builder.operation(Sqrt, &[x]).unwrap()[0];
            builder.operation(Unknown(3), &[x]).unwrap();
            let fusion = builder
                .finish(&[if project_sqrt { root } else { x }])
                .unwrap();
            let disabled = runtime
                .compile(
                    &fusion,
                    CompileOptions::new().policy(SpecializationPolicy::Disabled),
                )
                .unwrap();
            let preferred = runtime.compile(&fusion, CompileOptions::new()).unwrap();

            assert!(callbacks.snapshot().is_empty());
            assert!(disabled.report().unwrap().variants().is_empty());
            assert!(preferred.report().unwrap().variants().is_empty());

            let source_error = fusion
                .apply_unfused(&runtime, &[&input, &wrong])
                .expect_err("incompatible Add shapes");

            assert_eq!(source_error.kind(), ErrorKind::Shape);
            assert!(callbacks.snapshot().is_empty());

            for application in [
                Application::Source(&fusion),
                Application::Automatic(&fusion),
                Application::Compiled(&disabled),
                Application::Compiled(&preferred),
            ] {
                callbacks.clear();
                let error = application.run(&runtime, &[&input, &wrong]).err().unwrap();

                assert_eq!(error.kind(), source_error.kind());
                assert_eq!(error.message(), source_error.message());
                assert!(callbacks.snapshot().is_empty());

                let outputs = application.run(&runtime, &[&input, &input]).unwrap();

                assert_eq!(callbacks.snapshot(), [1, 2, 3]);
                assert_eq!(outputs.len(), 1);
                if project_sqrt {
                    // Negative real square roots publish NaN.
                    let values = outputs[0].to_vec::<f32>().unwrap();

                    assert_eq!(values[0].to_bits(), 1.0f32.to_bits());
                    assert!(values[1].is_nan());
                } else {
                    assert_eq!(bits(&outputs[0]), bits(&input));
                }
                assert_eq!(callbacks.snapshot(), [1, 2, 3]);
            }
        }
    });
}

#[test]
fn unreturned_content_failure_stops_effects_at_the_first_failing_node() {
    let callbacks = Arc::new(CallLog::default());
    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    unknown(&mut builder, Some(Arc::clone(&callbacks))).unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, -1.0]).unwrap();
        let dividend = Tensor::from_slice(&[4i64, 8]).unwrap();
        let zero = Tensor::from_slice(&[0i64, 0]).unwrap();
        let one = Tensor::from_slice(&[1i64, 1]).unwrap();
        let expected = dividend.div_floor(&zero).unwrap().eval().err().unwrap();

        let mut builder = Fusion::builder(&runtime);
        let slots: Vec<_> = [&input, &dividend, &zero]
            .into_iter()
            .map(|tensor| {
                builder
                    .input(TensorSpec::new(
                        tensor.dtype().identity(),
                        tensor.layout().clone(),
                        tensor.device().identity(),
                    ))
                    .unwrap()
            })
            .collect();

        builder.operation(Unknown(1), &slots[..1]).unwrap();
        builder.operation(DivFloor, &slots[1..]).unwrap();
        builder.operation(Unknown(2), &slots[..1]).unwrap();
        builder.operation(Remainder, &slots[1..]).unwrap();
        builder.operation(Unknown(3), &slots[..1]).unwrap();
        let fusion = builder.finish(&slots[..1]).unwrap();

        let disabled = runtime
            .compile(
                &fusion,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();
        let preferred = runtime.compile(&fusion, CompileOptions::new()).unwrap();

        assert_eq!(expected.kind(), ErrorKind::Execution);
        assert!(callbacks.snapshot().is_empty());
        assert!(disabled.report().unwrap().variants().is_empty());
        assert!(preferred.report().unwrap().variants().is_empty());

        for application in [
            Application::Source(&fusion),
            Application::Automatic(&fusion),
            Application::Compiled(&disabled),
            Application::Compiled(&preferred),
        ] {
            callbacks.clear();
            let error = application
                .run(&runtime, &[&input, &dividend, &zero])
                .expect_err("unreturned integer division must fail");

            assert_eq!(error.kind(), expected.kind());
            assert_eq!(error.message(), expected.message());
            assert_eq!(callbacks.snapshot(), [1]);

            callbacks.clear();
            let outputs = application
                .run(&runtime, &[&input, &dividend, &one])
                .unwrap();

            assert_eq!(callbacks.snapshot(), [1, 2, 3]);
            assert_eq!(outputs.len(), 1);
            assert_eq!(bits(&outputs[0]), bits(&input));
            assert_eq!(dividend.to_vec::<i64>().unwrap(), [4, 8]);
            assert_eq!(zero.to_vec::<i64>().unwrap(), [0, 0]);
            assert_eq!(one.to_vec::<i64>().unwrap(), [1, 1]);
        }
    });
}
