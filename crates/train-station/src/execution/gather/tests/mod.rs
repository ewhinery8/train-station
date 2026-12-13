use std::sync::Arc;

use crate::execution::gather::GATHERED_INPUTS;
use crate::execution::value::StorageState;
use crate::operation::TensorSpec;
use crate::ops::{Add, Mul, shared::tests::test_support::bits};
use crate::plan::{Choice, CompileOptions, Dimension, Executable, Fusion, Specialization};
use crate::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuThreading};
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, IndexSpec, Runtime, Tensor, TensorError};

fn definition(runtime: &Runtime, unused: Option<&[Dimension]>) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let dimensions = [Dimension::Runtime(0)];
    let left = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
        .unwrap();

    if let Some(unused) = unused {
        builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), unused)
            .unwrap();
    }

    let right = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
        .unwrap();

    let sum = builder.operation(Add, &[left, right]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, right]).unwrap()[0];

    builder.finish(&[product]).unwrap()
}

fn check_errors(
    (runtime, definition): (&Runtime, &Fusion),
    compiled: &Arc<Executable>,
    inputs: [&Tensor; 3],
) {
    // The first input's rank error must precede the unused input's dtype error.
    let wrong_rank = Tensor::from_iter((0..1025).map(|_| 1.0f32), &[1, 1025]).unwrap();
    let wrong_dtype = Tensor::from_slice(&[1.0f64]).unwrap();

    for (inputs, kind) in [
        (vec![inputs[0], inputs[2]], ErrorKind::Catalog),
        (vec![inputs[0], &wrong_rank, inputs[2]], ErrorKind::Shape),
        (vec![inputs[0], &wrong_dtype, inputs[2]], ErrorKind::Catalog),
        (vec![&wrong_rank, &wrong_dtype, inputs[2]], ErrorKind::Shape),
    ] {
        let ordinary = definition.apply_unfused(runtime, &inputs).err().unwrap();
        let actual = compiled.explain(&inputs).err().unwrap();

        assert_eq!(actual.kind(), kind);
        assert_eq!(actual.kind(), ordinary.kind());
        assert_eq!(actual.message(), ordinary.message());

        let actual = compiled.apply(&inputs).err().unwrap();
        assert_eq!(actual.kind(), ordinary.kind());
        assert_eq!(actual.message(), ordinary.message());
    }
}

fn check_used_gather(runtime: &Runtime, left: &Tensor, right: &Tensor) {
    let compiled = runtime
        .compile(&definition(runtime, None), CompileOptions::new())
        .unwrap();

    assert!(matches!(
        compiled.explain(&[left, right]).unwrap().choice(),
        Choice::Variant(_)
    ));

    let expected = bits(&left.add(right).unwrap().mul(right).unwrap());
    GATHERED_INPUTS.with(|counts| counts.borrow_mut().fill(0));
    assert_eq!(bits(&compiled.apply(&[left, right]).unwrap()[0]), expected);

    GATHERED_INPUTS.with(|counts| {
        assert!(counts.borrow()[0] > 0);
        assert_eq!(counts.borrow()[1], 0);
    });
}

fn check_source_failures(
    (runtime, definition): (&Runtime, &Fusion),
    compiled: &Arc<Executable>,
    unused: &Tensor,
) {
    let failed: Vec<_> = ["first operand failure", "second operand failure"]
        .into_iter()
        .map(|message| {
            let tensor = Tensor::from_iter((0..1025).map(|_| 1.0f32), &[1025]).unwrap();
            *tensor.value().storage.borrow_mut() =
                StorageState::BadOrder(TensorError::execution(message));
            tensor
        })
        .collect();

    let inputs = [&failed[0], unused, &failed[1]];
    let expected = definition.apply_unfused(runtime, &inputs).err().unwrap();
    let actual = compiled.apply(&inputs).err().unwrap();

    assert_eq!(expected.kind(), ErrorKind::Execution);
    assert_eq!(actual.kind(), expected.kind());
    assert_eq!(actual.message(), expected.message());
}

#[test]
fn compiled_iteration_unused_external_preserves_source() {
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let base = Tensor::from_iter((0..1025).map(|index| index as f32), &[1025]).unwrap();
        let left = base
            .index(&[IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            }])
            .unwrap();
        let right = Tensor::from_iter((0..1025).map(|index| index as f32 * 0.25), &[1025]).unwrap();

        for shape in [&[2, 3][..], &[7][..]] {
            let dimensions: Vec<_> = shape.iter().copied().map(Dimension::Fixed).collect();
            let definition = definition(&runtime, Some(&dimensions));
            let unused =
                Tensor::from_iter((0..shape.iter().product::<usize>()).map(|_| 1.0f32), shape)
                    .unwrap();
            let inputs = [&left, &unused, &right];

            let specs = inputs
                .iter()
                .map(|input| {
                    TensorSpec::new(
                        input.dtype().identity(),
                        input.layout().clone(),
                        input.device().identity(),
                    )
                })
                .collect();

            for specialization in [Specialization::Exact(specs), Specialization::Shape] {
                runtime.clear_selected_paths();
                GATHERED_INPUTS.with(|counts| counts.borrow_mut().fill(0));
                let before = runtime.memory_stats();
                let workers = runtime.cpu_executor().started_worker_count();

                let compiled = runtime
                    .compile(
                        &definition,
                        CompileOptions::new().specialize(specialization),
                    )
                    .unwrap();

                assert_eq!(runtime.memory_stats(), before);
                assert_eq!(runtime.cpu_executor().started_worker_count(), workers);
                assert!(runtime.selected_paths().is_empty());
                assert!(compiled.report().unwrap().variants().is_empty());
                assert_eq!(
                    compiled.explain(&inputs).unwrap().choice(),
                    Choice::Fallback
                );

                let expected = definition.apply_unfused(&runtime, &inputs).unwrap();
                assert_eq!(
                    bits(&compiled.apply(&inputs).unwrap()[0]),
                    bits(&expected[0])
                );
                check_errors((&runtime, &definition), &compiled, inputs);
                check_source_failures((&runtime, &definition), &compiled, &unused);
                GATHERED_INPUTS.with(|counts| {
                    assert!(counts.borrow().iter().all(|&count| count == 0));
                });
            }
        }

        // A genuinely read, reversed operand exercises the counted gather path.
        check_used_gather(&runtime, &left, &right);
    });
}
