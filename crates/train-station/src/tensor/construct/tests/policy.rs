//! Constructor placement and absence of implicit host value fills.

use std::cell::Cell;
use std::sync::atomic::Ordering;

use crate::tensor::construct::tests::device::Backend;
use crate::{
    BF16_DTYPE, BOOL_DTYPE, Bool, BuiltinCpuProvider, C64_DTYPE, C128_DTYPE, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Runtime, Tensor,
    TensorBuilder, TensorError, TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
    U128_DTYPE,
};

thread_local! {
    static HOST_FILLS: Cell<usize> = const { Cell::new(0) };
}

pub(in super::super) fn record_host_fill() {
    HOST_FILLS.with(|count| count.set(count.get() + 1));
}

fn counts(backend: &Backend) -> (usize, usize, usize) {
    (
        HOST_FILLS.with(Cell::get),
        backend.fills.load(Ordering::SeqCst),
        backend.copies.load(Ordering::SeqCst),
    )
}

fn refuse(result: Result<Tensor, TensorError>) {
    assert_eq!(
        result.expect_err("unsupported fill").kind(),
        ErrorKind::Device
    );
}

#[test]
fn value_constructors_use_native_fill_without_upload_or_host_fill() {
    for submitted in [false, true] {
        let (runtime, device, backend) = Backend::runtime(submitted);
        runtime.enter(|| {
            for shape in [&[][..], &[0][..], &[17][..]] {
                let source =
                    Tensor::from_iter(std::iter::repeat_n(2.0f32, shape.iter().product()), shape)
                        .unwrap();
                let options = TensorOptions::default();
                let before = counts(&backend);

                let outputs = [
                    (Tensor::zeros(shape), 0.0f32),
                    (Tensor::ones(shape), 1.0),
                    (Tensor::full(shape, -0.0), -0.0),
                    (Tensor::zeros_with(shape, options), 0.0),
                    (Tensor::ones_with(shape, options), 1.0),
                    (Tensor::full_with(shape, -0.0f32, options), -0.0),
                    (source.zeros_like(), 0.0),
                    (source.ones_like(), 1.0),
                    (source.full_like(-0.0f32), -0.0),
                ];

                assert_eq!(
                    counts(&backend),
                    (
                        before.0,
                        before.1 + 9 * usize::from(source.numel() != 0),
                        before.2
                    )
                );

                for (output, expected) in outputs {
                    let output = output.unwrap();
                    assert_eq!(output.dtype(), &F32_DTYPE);
                    assert_eq!(output.device(), &device);
                    assert_eq!(output.shape(), shape);
                    assert!(
                        output
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .all(|value| { value.to_bits() == expected.to_bits() })
                    );
                }

                let before = counts(&backend);
                let outputs = [
                    Tensor::empty(shape).unwrap(),
                    Tensor::empty_with(shape, options).unwrap(),
                    source.empty_like().unwrap(),
                ];
                assert_eq!(counts(&backend), before);
                for output in &outputs {
                    assert_eq!(output.device(), &device);
                    assert!(output.value().is_uninitialized());
                    output.eval().unwrap();
                }

                assert_eq!(
                    counts(&backend),
                    (
                        before.0,
                        before.1 + 3 * usize::from(source.numel() != 0),
                        before.2
                    )
                );
            }
        });
    }
}

#[test]
fn unsupported_value_constructors_refuse_before_allocation_or_host_fill() {
    let (runtime, device, backend) = Backend::runtime(false);
    runtime.enter(|| {
        let cpu = *runtime.cpu_device().unwrap();

        for dtype in [
            &BOOL_DTYPE,
            &I8_DTYPE,
            &U8_DTYPE,
            &I16_DTYPE,
            &U16_DTYPE,
            &I32_DTYPE,
            &U32_DTYPE,
            &I64_DTYPE,
            &U64_DTYPE,
            &I128_DTYPE,
            &U128_DTYPE,
            &F16_DTYPE,
            &BF16_DTYPE,
            &F64_DTYPE,
            &C64_DTYPE,
            &C128_DTYPE,
        ] {
            for shape in [&[][..], &[0][..], &[17][..]] {
                let source = Tensor::zeros_with(shape, TensorOptions::new(dtype).with_device(cpu))
                    .unwrap()
                    .to_device(&device)
                    .unwrap();
                let before = counts(&backend);
                let allocations = backend.allocations.load(Ordering::SeqCst);

                for options in [
                    TensorOptions::new(dtype),
                    TensorOptions::new(dtype).with_device(device),
                ] {
                    refuse(Tensor::zeros_with(shape, options));
                    refuse(Tensor::ones_with(shape, options));
                    refuse(Tensor::full_with(shape, 3i32, options));
                    refuse(Tensor::empty_with(shape, options));
                }

                refuse(source.zeros_like());
                refuse(source.ones_like());
                refuse(source.full_like(3i32));
                refuse(source.empty_like());

                assert_eq!(counts(&backend), before);
                assert_eq!(backend.allocations.load(Ordering::SeqCst), allocations);
            }
        }

        // The same refusal applies to F32 when the provider declares no native fill.
        backend.disable_fill.store(true, Ordering::SeqCst);
        let before = counts(&backend);
        for shape in [&[][..], &[0][..], &[17][..]] {
            refuse(Tensor::zeros(shape));
            refuse(Tensor::ones(shape));
            refuse(Tensor::full(shape, 3.0));
            refuse(Tensor::empty(shape));
        }
        assert_eq!(counts(&backend), before);
    });
}

#[test]
fn data_constructors_upload_once_without_native_fill() {
    let (runtime, device, backend) = Backend::runtime(false);
    backend.disable_fill.store(true, Ordering::SeqCst);

    runtime.enter(|| {
        let before = counts(&backend);
        let scalar = Tensor::scalar(-0.0f32).unwrap();
        let slice = Tensor::from_slice(&[i64::MIN, i64::MAX]).unwrap();
        let iter = Tensor::from_iter([1i64, -2], &[1, 2]).unwrap();
        let flags = Tensor::from_bool_slice(&[false, true]).unwrap();

        let mut builder = TensorBuilder::<i64>::try_new(&runtime, &[2]).unwrap();
        builder.extend(&[7]).unwrap();
        builder.extend(&[-9]).unwrap();

        // Publication uses the builder's owner even when a different runtime is current.
        let built = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap()
            .enter(|| builder.finish())
            .unwrap();

        assert_eq!(counts(&backend), (before.0, before.1, before.2 + 5));
        for tensor in [&scalar, &slice, &iter, &flags, &built] {
            assert_eq!(tensor.device(), &device);
        }
        assert_eq!(
            scalar.to_vec::<f32>().unwrap()[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(slice.to_vec::<i64>().unwrap(), [i64::MIN, i64::MAX]);
        assert_eq!(iter.to_vec::<i64>().unwrap(), [1, -2]);
        assert_eq!(flags.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1)]);
        assert_eq!(built.to_vec::<i64>().unwrap(), [7, -9]);

        let before = counts(&backend);
        let empty = TensorBuilder::<i64>::try_new(&runtime, &[0])
            .unwrap()
            .finish()
            .unwrap();
        assert_eq!(empty.device(), &device);
        assert_eq!(counts(&backend), before);
    });
}

#[test]
fn failed_builder_upload_publishes_nothing_and_recovers() {
    let (runtime, device, backend) = Backend::runtime(false);
    backend.fail_copy.store(true, Ordering::SeqCst);

    let mut builder = TensorBuilder::<i64>::try_new(&runtime, &[2]).unwrap();
    builder.extend(&[1, 2]).unwrap();
    assert_eq!(builder.finish().err().unwrap().kind(), ErrorKind::Execution);
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    assert_eq!(backend.fills.load(Ordering::SeqCst), 0);

    backend.fail_copy.store(false, Ordering::SeqCst);
    let mut builder = TensorBuilder::<i64>::try_new(&runtime, &[2]).unwrap();
    builder.extend(&[3, 4]).unwrap();
    let output = builder.finish().unwrap();
    assert_eq!(output.device(), &device);
    assert_eq!(output.to_vec::<i64>().unwrap(), [3, 4]);
}

#[test]
fn explicit_cpu_value_constructors_keep_host_fills_under_a_device_default() {
    let (runtime, device, backend) = Backend::runtime(false);

    runtime.enter(|| {
        let cpu = *runtime.cpu_device().unwrap();
        let source = Tensor::from_slice(&[1i64, 2]).unwrap();
        let host = source.to_device(&cpu).unwrap();
        assert_eq!(source.device(), &device);

        let options = TensorOptions::new(&I64_DTYPE).with_device(cpu);
        let before = counts(&backend);
        let outputs = [
            Tensor::zeros_with(&[2], options).unwrap(),
            Tensor::ones_with(&[2], options).unwrap(),
            Tensor::full_with(&[2], 3i64, options).unwrap(),
            host.zeros_like().unwrap(),
            host.ones_like().unwrap(),
            host.full_like(3i64).unwrap(),
        ];
        assert_eq!(counts(&backend), (before.0 + 6, before.1, before.2));
        for (output, expected) in outputs.into_iter().zip([0, 1, 3, 0, 1, 3]) {
            assert_eq!(output.device(), &cpu);
            assert_eq!(output.to_vec::<i64>().unwrap(), [expected; 2]);
        }

        let before = counts(&backend);
        for empty in [
            Tensor::empty_with(&[2], options).unwrap(),
            host.empty_like().unwrap(),
        ] {
            assert_eq!(empty.device(), &cpu);
            assert_eq!(empty.to_vec::<i64>().unwrap(), [0; 2]);
        }
        assert_eq!(counts(&backend), before);
    });
}
