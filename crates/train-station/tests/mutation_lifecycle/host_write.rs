//! `host_write` and `try_write`: admission, snapshot state and failure state.
mod preflight;

use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::*;
use crate::each_dtype;

fn check_dtype<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    let _guard = no_grad();
    let mut tensor = base(&[2, 3], dtype);

    let before = tensor.to_vec::<T>().unwrap();
    let alias = tensor.clone();
    // A shared handle makes the storage non-exclusive: try_write refuses before the body.
    let mut called = false;
    let refusal = tensor.try_write::<T, _>(|_| called = true);
    assert_eq!(kind(refusal), ErrorKind::Allocation, "{label}");
    assert!(!called, "{label}");
    assert_eq!(tensor.to_vec::<T>().unwrap(), before, "{label}");

    // host_write copies first: the body sees all six elements and the alias keeps its bytes.
    let length = tensor
        .host_write::<T, _>(|slice| {
            slice.swap(0, 5);
            slice.len()
        })
        .unwrap();
    assert_eq!(length, 6, "{label}");
    let mut swapped = before.clone();
    swapped.swap(0, 5);
    assert_eq!(tensor.to_vec::<T>().unwrap(), swapped, "{label}");
    assert_eq!(alias.to_vec::<T>().unwrap(), before, "{label}");

    // The written handle is now exclusive, so try_write runs without allocating.
    tensor.try_write::<T, _>(|slice| slice.swap(0, 5)).unwrap();
    assert_eq!(tensor.to_vec::<T>().unwrap(), before, "{label}");
    drop(alias);

    // The element type must be the tensor's own.
    if is(dtype, &U8_DTYPE) {
        assert_eq!(
            kind(tensor.host_write::<i8, _>(|_| ())),
            ErrorKind::Dtype,
            "{label}"
        );
    } else {
        assert_eq!(
            kind(tensor.host_write::<u8, _>(|_| ())),
            ErrorKind::Dtype,
            "{label}"
        );
    }
}

#[test]
fn all_seventeen_dtypes_admit_a_write_with_their_own_element_type_only() {
    each_dtype!(check_dtype);
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct AlternateBool(u8);

// SAFETY: same one-byte layout, canonical encodings and truth values as Bool.
// Other bytes are valid Rust values but invalid stored Boolean elements.
unsafe impl Element for AlternateBool {
    #[inline]
    fn descriptor() -> &'static Dtype {
        static DESCRIPTOR: Dtype = BOOL_DTYPE;
        &DESCRIPTOR
    }
}

fn check_boolean_mutation<T: Element>(encode: fn(u8) -> T) {
    let before = [Bool(1), Bool(0), Bool(1), Bool(0), Bool(1)];
    let expected = [Bool(0), Bool(1), Bool(1), Bool(1), Bool(1)];

    for no_allocate in [false, true] {
        for unwind in [false, true] {
            for shared in [false, true] {
                let mut tensor = Tensor::from_slice(&before).unwrap();
                let alias = shared.then(|| tensor.clone());
                if shared {
                    let mut called = false;
                    assert_eq!(
                        kind(tensor.try_write::<T, _>(|_| called = true)),
                        ErrorKind::Allocation
                    );
                    assert!(!called);
                    assert_eq!(tensor.to_vec::<Bool>().unwrap(), before);
                    if no_allocate {
                        tensor.host_write::<T, _>(|_| ()).unwrap();
                    }
                }

                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let body = |elements: &mut [T]| {
                        assert_eq!(elements.len(), before.len());
                        for (element, byte) in elements.iter_mut().zip([0, 1, 2, 255]) {
                            *element = encode(byte);
                        }
                        assert!(!unwind, "planted Boolean write panic");
                        37
                    };
                    if no_allocate {
                        tensor.try_write(body)
                    } else {
                        tensor.host_write(body)
                    }
                }));

                if unwind {
                    assert!(outcome.is_err());
                } else {
                    assert_eq!(outcome.unwrap().unwrap(), 37);
                }

                assert_eq!(tensor.to_vec::<Bool>().unwrap(), expected);
                assert_eq!(
                    tensor.bitwise_not().unwrap().to_vec::<Bool>().unwrap(),
                    [Bool(1), Bool(0), Bool(0), Bool(0), Bool(0)]
                );
                if let Some(alias) = alias {
                    assert_eq!(alias.to_vec::<Bool>().unwrap(), before);
                }
                tensor.try_write::<T, _>(|_| ()).unwrap();
            }
        }
    }
}

#[test]
fn boolean_mutation_preserves_encoding_on_return_and_unwind() {
    let _guard = no_grad();
    check_boolean_mutation(Bool);
    check_boolean_mutation(AlternateBool);

    let source = Tensor::from_slice(&[Bool(0); 12]).unwrap();
    let mut window = source.narrow(0, 7, 5).unwrap();
    window
        .host_write::<AlternateBool, _>(|elements| elements.fill(AlternateBool(2)))
        .unwrap();
    assert_eq!(window.to_vec::<Bool>().unwrap(), [Bool(1); 5]);
    assert_eq!(source.to_vec::<Bool>().unwrap(), [Bool(0); 12]);

    let mut empty = Tensor::from_slice::<Bool>(&[]).unwrap();
    assert_eq!(
        empty.host_write::<Bool, _>(|values| values.len()).unwrap(),
        0
    );
    assert_eq!(
        empty
            .try_write::<AlternateBool, _>(|values| values.len())
            .unwrap(),
        0
    );
}

#[test]
fn a_write_needs_no_grad_even_for_an_untracked_tensor() {
    let mut tensor = plain(&[1.0, 2.0]);
    assert_eq!(
        kind(tensor.host_write::<f32, _>(|_| ())),
        ErrorKind::Gradient
    );
    assert_eq!(
        kind(tensor.try_write::<f32, _>(|_| ())),
        ErrorKind::Gradient
    );

    {
        let _guard = no_grad();
        tensor.host_write::<f32, _>(|slice| slice[0] = 5.0).unwrap();
        // Re-enabling recording inside no_grad refuses again.
        let _inner = enable_grad();
        assert_eq!(
            kind(tensor.host_write::<f32, _>(|_| ())),
            ErrorKind::Gradient
        );
    }

    assert_eq!(values(&tensor), [5.0, 2.0]);
}

#[test]
fn a_tracked_nonleaf_is_refused_and_a_leaf_or_detached_copy_is_admitted() {
    let mut leaf = plain(&[1.0, 2.0]).requires_grad(true).unwrap();
    let mut hidden = leaf.mul(&plain(&[3.0, 3.0])).unwrap();
    let mut detached = hidden.detach();

    let _guard = no_grad();
    assert_eq!(
        kind(hidden.host_write::<f32, _>(|_| ())),
        ErrorKind::Gradient
    );
    assert_eq!(
        kind(hidden.try_write::<f32, _>(|_| ())),
        ErrorKind::Gradient
    );
    assert_eq!(values(&hidden), [3.0, 6.0]);

    detached
        .host_write::<f32, _>(|slice| slice[0] = 0.0)
        .unwrap();
    assert_eq!(values(&detached), [0.0, 6.0]);
    leaf.host_write::<f32, _>(|slice| slice[1] = 7.0).unwrap();
    assert_eq!(values(&leaf), [1.0, 7.0]);
    assert_eq!(values(&hidden), [3.0, 6.0]);
}

#[test]
fn views_that_are_not_contiguous_native_runs_are_refused_as_layout() {
    let _guard = no_grad();
    let matrix = base(&[3, 4], &F32_DTYPE);
    let mut transposed = matrix.transpose(0, 1).unwrap();
    let mut expanded = plain(&[1.0, 2.0]).expand(&[3, 2]).unwrap();
    let mut strided = matrix.narrow(1, 1, 2).unwrap();

    for view in [&mut transposed, &mut expanded, &mut strided] {
        assert_eq!(kind(view.host_write::<f32, _>(|_| ())), ErrorKind::Layout);
        assert_eq!(kind(view.try_write::<f32, _>(|_| ())), ErrorKind::Layout);
    }
    assert_eq!(values(&expanded), [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
}

#[test]
fn an_offset_window_writes_its_own_elements_and_leaves_the_source_alone() {
    let _guard = no_grad();
    for (start, reuse) in [(1, false), (5, true)] {
        let runtime = Runtime::builder()
            .memory_policy(MemoryPolicy::DEFAULT.with_retention(RetentionMode::Fixed))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            let source = base(&[8, 3], &F32_DTYPE);
            let original = values(&source);
            let mut window = source.narrow(0, start as i64, 2).unwrap();
            let layout = window.layout().clone();
            let before = original[start * 3..(start + 2) * 3].to_vec();

            // Also exercise replacement of a shared Value, not just a shared lease.
            let snapshot = reuse.then(|| window.clone());
            if reuse {
                let spare = Tensor::full(&[start + 2, 3], -99.0).unwrap();
                spare.eval().unwrap();
                drop(spare);
            }
            let pool_before = runtime.memory_diagnostics();

            let length = window
                .host_write::<f32, _>(|slice| {
                    assert_eq!(slice, before.as_slice());
                    slice[1] = -1.0;
                    slice.len()
                })
                .unwrap();

            assert_eq!(length, 6);
            assert_eq!(window.layout(), &layout);
            let mut expected = before.clone();
            expected[1] = -1.0;
            assert_eq!(values(&window), expected);
            assert_eq!(values(&source), original);

            if let Some(snapshot) = snapshot {
                assert_eq!(values(&snapshot), before);
            }
            if reuse {
                let pool_after = runtime.memory_diagnostics();
                assert_eq!(pool_after.hits, pool_before.hits + 1);
                assert_eq!(pool_after.upstream, pool_before.upstream);
            }

            window
                .try_write::<f32, _>(|slice| slice[1] = before[1])
                .unwrap();
            assert_eq!(values(&window), before);
            assert_eq!(values(&source), original);
        });
    }
}

#[test]
fn an_empty_offset_window_preserves_its_layout_and_source() {
    let _guard = no_grad();
    let source = base(&[4, 3], &F32_DTYPE);
    let original = values(&source);
    let mut window = source.narrow(0, 3, 1).unwrap().narrow(0, 1, 0).unwrap();
    let layout = window.layout().clone();
    assert!(layout.byte_offset() > 0);

    assert_eq!(window.host_write::<f32, _>(|slice| slice.len()).unwrap(), 0);
    assert_eq!(window.try_write::<f32, _>(|slice| slice.len()).unwrap(), 0);
    assert_eq!(window.layout(), &layout);
    assert!(values(&window).is_empty());
    assert_eq!(values(&source), original);
}

#[test]
fn a_panicking_offset_write_preserves_unedited_elements_and_advances_the_leaf() {
    let _guard = no_grad();
    let source = base(&[8, 3], &F32_DTYPE);
    let original = values(&source);
    let mut window = source.narrow(0, 5, 2).unwrap().requires_grad(true).unwrap();
    let layout = window.layout().clone();
    let before = original[15..21].to_vec();
    let mut stale = window.clone();
    let reader = window.host_read::<f32>().unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        window
            .host_write::<f32, _>(|slice| {
                assert_eq!(slice, before.as_slice());
                slice[1] = -1.0;
                panic!("planted offset body panic");
            })
            .unwrap();
    }));

    assert!(panicked.is_err());
    let mut expected = before.clone();
    expected[1] = -1.0;
    assert_eq!(values(&window), expected);
    assert_eq!(window.layout(), &layout);
    assert_eq!(reader.as_slice(), before);
    assert_eq!(values(&stale), before);
    assert_eq!(values(&source), original);
    let mut called = false;
    assert_eq!(
        kind(stale.host_write::<f32, _>(|_| called = true)),
        ErrorKind::Gradient
    );
    assert!(!called);
    window
        .try_write::<f32, _>(|slice| slice[1] = before[1])
        .unwrap();
    assert_eq!(values(&window), before);
}

#[test]
fn empty_and_rank_zero_tensors_write_without_touching_elements() {
    let _guard = no_grad();
    let mut empty = Tensor::zeros(&[2, 0, 3]).unwrap();
    let length = empty.host_write::<f32, _>(|slice| slice.len()).unwrap();
    assert_eq!(length, 0);
    assert_eq!(empty.try_write::<f32, _>(|slice| slice.len()).unwrap(), 0);
    assert_eq!(empty.shape(), [2, 0, 3]);

    let mut scalar = Tensor::scalar(4.0f32).unwrap();
    scalar
        .host_write::<f32, _>(|slice| slice[0] += 1.0)
        .unwrap();
    assert_eq!(values(&scalar), [5.0]);
}

#[test]
fn a_deferred_input_is_realized_first_and_a_failing_one_never_runs_the_body() {
    let _guard = no_grad();
    let mut sum = plain(&[1.0, 2.0]).add(&plain(&[10.0, 20.0])).unwrap();
    sum.host_write::<f32, _>(|slice| slice[1] = 0.5).unwrap();
    assert_eq!(values(&sum), [11.0, 0.5]);

    let indices = Tensor::from_slice(&[2i64]).unwrap();
    let mut bad = Tensor::ones(&[2]).unwrap().gather(0, &indices).unwrap();
    let mut called = false;
    assert_eq!(
        kind(bad.host_write::<f32, _>(|_| called = true)),
        ErrorKind::Index
    );
    assert!(!called);

    // try_write refuses failed storage; observation preserves the producer's error.
    assert_eq!(kind(bad.try_write::<f32, _>(|_| ())), ErrorKind::Allocation);
    assert_eq!(kind(bad.to_vec::<f32>()), ErrorKind::Index);
}

#[test]
fn a_panicking_body_keeps_its_partial_write_and_the_tensor_stays_usable() {
    let _guard = no_grad();
    let mut tensor = plain(&[1.0, 2.0, 3.0]);
    let reader = tensor.host_read::<f32>().unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        tensor
            .host_write::<f32, _>(|slice| {
                slice[0] = 9.0;
                panic!("planted body panic");
            })
            .unwrap();
    }));

    assert!(panicked.is_err());
    assert_eq!(values(&tensor), [9.0, 2.0, 3.0]);
    assert_eq!(reader.as_slice(), [1.0, 2.0, 3.0]);
    drop(reader);
    tensor.try_write::<f32, _>(|slice| slice[2] = 4.0).unwrap();
    assert_eq!(values(&tensor), [9.0, 2.0, 4.0]);
    assert_eq!(
        values(&tensor.add(&plain(&[1.0; 3])).unwrap()),
        [10.0, 3.0, 5.0]
    );
}

#[test]
fn a_write_leaves_values_derived_earlier_and_detach_snapshots_unchanged() {
    let mut source = plain(&[1.0, 2.0]);
    let doubled = source.mul(&plain(&[2.0, 2.0])).unwrap();
    let detached = source.detach();
    let reader = source.host_read::<f32>().unwrap();

    let _guard = no_grad();
    source
        .host_write::<f32, _>(|slice| slice.fill(100.0))
        .unwrap();

    assert_eq!(values(&source), [100.0, 100.0]);
    assert_eq!(values(&doubled), [2.0, 4.0]);
    assert_eq!(values(&detached), [1.0, 2.0]);
    assert_eq!(reader.as_slice(), [1.0, 2.0]);
}
