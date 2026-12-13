//! Refusal kinds, their order and the failed-publication state of the ready constructors: a
//! refused call publishes nothing, leaks no storage and leaves the runtime usable.
use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::memory::MemoryPolicy;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, I64_DTYPE, Runtime, Tensor, TensorError,
    TensorOptions,
};

use super::Bool;

fn refused<T>(result: Result<T, TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

/// Yields `count` ones but reports `hint` as its size.
struct Hinted {
    count: usize,
    hint: (usize, Option<usize>),
}

impl Iterator for Hinted {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        self.count = self.count.checked_sub(1)?;
        Some(1.0)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.hint
    }
}

fn hinted(count: usize, hint: (usize, Option<usize>)) -> Hinted {
    Hinted { count, hint }
}

#[test]
fn element_count_mismatch_is_shape_for_every_hint_and_shape() {
    let shapes: [&[usize]; 5] = [&[], &[0], &[3], &[2, 0, 3], &[1; 9]];
    for shape in shapes {
        let numel: usize = shape.iter().product();
        for count in [numel + 1, numel + 2, numel.saturating_sub(1)] {
            if count == numel {
                continue;
            }
            let exact = (count, Some(count));
            for hint in [
                exact,
                (0, None),
                (0, Some(count)),
                (count, None),
                (usize::MAX, None),
            ] {
                let result = Tensor::from_iter(hinted(count, hint), shape);
                assert_eq!(
                    refused(result),
                    ErrorKind::Shape,
                    "{shape:?} {count} {hint:?}"
                );
            }
        }

        // A hint that lies about an exact count is still caught while writing.
        let lying = hinted(numel + 1, (numel, Some(numel)));
        assert_eq!(refused(Tensor::from_iter(lying, shape)), ErrorKind::Shape);
        if numel > 0 {
            let lying = hinted(numel - 1, (numel, Some(numel)));
            assert_eq!(refused(Tensor::from_iter(lying, shape)), ErrorKind::Shape);
        }

        // The right count under any hint is accepted.
        for hint in [(numel, Some(numel)), (0, None), (0, Some(numel + 3))] {
            let tensor = Tensor::from_iter(hinted(numel, hint), shape).unwrap();
            assert_eq!(tensor.to_vec::<f32>().unwrap(), vec![1.0; numel]);
        }
    }

    let huge = hinted(0, (usize::MAX, Some(usize::MAX)));
    assert_eq!(refused(Tensor::from_iter(huge, &[2])), ErrorKind::Shape);
}

#[test]
fn noncanonical_bool_bytes_are_dtype_at_any_position() {
    for byte in [2u8, 3, 0x80, 0xff] {
        for position in [0usize, 1, 3] {
            let flags: Vec<Bool> = (0..4)
                .map(|index| Bool(if index == position { byte } else { 1 }))
                .collect();
            assert_eq!(
                refused(Tensor::from_iter(flags.iter().copied(), &[4])),
                ErrorKind::Dtype
            );
        }
        assert_eq!(refused(Tensor::scalar(Bool(byte))), ErrorKind::Dtype);
    }

    // The count check comes first when both are wrong.
    assert_eq!(
        refused(Tensor::from_iter([Bool(2)], &[2])),
        ErrorKind::Shape
    );
    assert_eq!(
        refused(Tensor::from_iter([Bool(2), Bool(1)], &[0])),
        ErrorKind::Shape
    );
}

#[test]
fn unaddressable_shapes_are_layout_for_every_entry_point() {
    let shapes: [&[usize]; 3] = [&[usize::MAX], &[usize::MAX, 2], &[1 << 62]];
    for shape in shapes {
        assert_eq!(
            refused(Tensor::zeros(shape)),
            ErrorKind::Layout,
            "{shape:?}"
        );
        assert_eq!(refused(Tensor::ones(shape)), ErrorKind::Layout);
        assert_eq!(refused(Tensor::full(shape, 1.0)), ErrorKind::Layout);
        let wide = TensorOptions::new(&I64_DTYPE);
        assert_eq!(refused(Tensor::zeros_with(shape, wide)), ErrorKind::Layout);
        assert_eq!(
            refused(Tensor::from_iter(std::iter::empty::<f32>(), shape)),
            ErrorKind::Layout
        );
    }

    // Empty shapes address nothing even when unused strides overflow.
    for shape in [
        &[0, usize::MAX][..],
        &[usize::MAX, 0][..],
        &[usize::MAX, usize::MAX, 0][..],
    ] {
        for tensor in [
            Tensor::zeros(shape),
            Tensor::ones(shape),
            Tensor::full(shape, 1.0),
            Tensor::from_iter(std::iter::empty::<f32>(), shape),
        ] {
            let tensor = tensor.unwrap();
            assert_eq!(tensor.numel(), 0);
            assert!(tensor.to_vec::<f32>().unwrap().is_empty());
        }
        let wide = Tensor::zeros_with(shape, TensorOptions::new(&I64_DTYPE)).unwrap();
        assert_eq!(wide.numel(), 0);
        assert!(wide.to_vec::<i64>().unwrap().is_empty());
    }
}

#[test]
fn a_shape_larger_than_the_budget_is_allocation_and_the_runtime_recovers() {
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(1024, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        assert_eq!(refused(Tensor::zeros(&[1 << 40])), ErrorKind::Allocation);
        assert_eq!(refused(Tensor::zeros(&[257])), ErrorKind::Allocation);
        assert_eq!(refused(Tensor::full(&[257], 2.0)), ErrorKind::Allocation);
        assert_eq!(
            refused(Tensor::from_iter(std::iter::repeat_n(1.0f32, 257), &[257])),
            ErrorKind::Allocation
        );

        let fits = Tensor::zeros(&[256]).unwrap();
        assert_eq!(fits.to_vec::<f32>().unwrap(), vec![0.0; 256]);
    });
}

#[test]
fn backing_refusal_reports_requested_charged_limit_and_the_live_setter() {
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(1024, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let live = Tensor::zeros(&[256]).unwrap();
        let before = runtime.memory_stats();
        for (elements, bytes, reason) in [
            (16, 64, "backing limit exceeded"),
            (512, 2048, "allocation charge exceeds backing limit"),
        ] {
            let error = Tensor::zeros(&[elements]).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert_eq!(
                error.message(),
                format!(
                    "{reason}: requested {bytes} bytes, charged 1024 bytes, limit 1024 bytes; adjust with Runtime::set_memory_policy"
                )
            );
            assert_eq!(runtime.memory_stats(), before);
        }

        drop(live);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    });
}

#[test]
fn zero_budget_refuses_nonempty_storage_only() {
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(0, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        assert_eq!(refused(Tensor::scalar(1.0f32)), ErrorKind::Allocation);
        assert_eq!(
            refused(Tensor::from_slice(&[1.0f32])),
            ErrorKind::Allocation
        );
        assert_eq!(
            refused(Tensor::from_bool_slice(&[true])),
            ErrorKind::Allocation
        );
        assert_eq!(refused(Tensor::zeros(&[1])), ErrorKind::Allocation);
        assert_eq!(refused(Tensor::ones(&[1])), ErrorKind::Allocation);
        assert_eq!(refused(Tensor::full(&[1], 1.0)), ErrorKind::Allocation);
        let wide = TensorOptions::new(&I64_DTYPE);
        assert_eq!(
            refused(Tensor::zeros_with(&[1], wide)),
            ErrorKind::Allocation
        );

        // Empty values need no storage; the count check precedes the storage request.
        assert!(Tensor::zeros(&[0]).is_ok());
        assert!(Tensor::from_slice::<f32>(&[]).is_ok());
        assert_eq!(refused(Tensor::from_iter([1.0f32], &[2])), ErrorKind::Shape);
    });
}

#[test]
fn failed_writes_release_their_storage() {
    // Cache limit 0 and a backing limit of one 256-element tensor: any leaked partial write
    // shows up as a later refusal.
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(1024, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        for _ in 0..32 {
            assert_eq!(
                refused(Tensor::from_iter(hinted(65, (0, None)), &[64])),
                ErrorKind::Shape
            );
            assert_eq!(
                refused(Tensor::from_iter(hinted(63, (0, None)), &[64])),
                ErrorKind::Shape
            );
            let flags = (0..64).map(|index| Bool(if index == 63 { 2 } else { 0 }));
            assert_eq!(refused(Tensor::from_iter(flags, &[64])), ErrorKind::Dtype);
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let panicking = (0..64).map(|index| {
                    assert!(index < 40, "iterator failure");
                    1.0f32
                });
                Tensor::from_iter(panicking, &[64])
            }));
            assert!(unwound.is_err());
        }

        let first = Tensor::zeros(&[256]).unwrap();
        assert_eq!(first.to_vec::<f32>().unwrap(), vec![0.0; 256]);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 1024);
        assert_eq!(refused(Tensor::zeros(&[1])), ErrorKind::Allocation);
        drop(first);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    });
}

#[test]
fn dtype_precedes_layout_precedes_count_precedes_device_in_an_incomplete_runtime() {
    let mut builder = Runtime::builder();
    builder.register_dtype(F32_DTYPE).unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        // I64 is not installed: Dtype even for an unaddressable shape or a wrong count.
        assert_eq!(refused(Tensor::scalar(1i64)), ErrorKind::Dtype);
        assert_eq!(
            refused(Tensor::from_iter([1i64], &[usize::MAX])),
            ErrorKind::Dtype
        );
        assert_eq!(refused(Tensor::from_slice(&[true as u8])), ErrorKind::Dtype);
        assert_eq!(
            refused(Tensor::zeros_with(
                &[usize::MAX],
                TensorOptions::new(&I64_DTYPE)
            )),
            ErrorKind::Dtype
        );

        // F32 is installed but no CPU device is: layout, then count, are judged first.
        assert_eq!(
            refused(Tensor::from_iter([1.0f32], &[usize::MAX])),
            ErrorKind::Layout
        );
        assert_eq!(refused(Tensor::zeros(&[usize::MAX])), ErrorKind::Layout);
        assert_eq!(refused(Tensor::from_iter([1.0f32], &[2])), ErrorKind::Shape);
        assert_eq!(refused(Tensor::scalar(1.0f32)), ErrorKind::Device);
        assert_eq!(refused(Tensor::zeros(&[2])), ErrorKind::Device);
        assert_eq!(refused(Tensor::full(&[2], 1.0)), ErrorKind::Device);
    });
}
