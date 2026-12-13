use std::fmt::Debug;

use crate::common::*;
use crate::each_dtype;

fn check_reads<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    for shape in [
        &[][..],
        &[0],
        &[2, 0, 3],
        &[5],
        &[3, 4],
        &[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    ] {
        let (tensor, values) = base(shape, dtype);
        let want = expected::<T>(&values, shape, dtype);
        assert_eq!(tensor.to_vec::<T>().unwrap(), want, "{label} {shape:?}");
        let read = tensor.host_read::<T>().unwrap();
        assert_eq!(read.as_slice(), want, "{label} {shape:?}");
        assert_eq!(read.as_ref(), want.as_slice(), "{label} {shape:?}");
    }

    // An outer window is contiguous and borrowed at its offset.
    let (matrix, values) = base(&[4, 3], dtype);
    let window = matrix.narrow(0, 1, 2).unwrap();
    let want = expected::<T>(&values[3..9], &[2, 3], dtype);
    assert_eq!(window.host_read::<T>().unwrap().as_slice(), want, "{label}");

    // A transposed view is gathered by to_vec and refused by host_read, as Layout.
    let view = matrix.transpose(0, 1).unwrap();
    let logical = expected::<T>(&permuted(&values, &[4, 3], &[1, 0]), &[3, 4], dtype);
    assert_eq!(view.to_vec::<T>().unwrap(), logical, "{label}");
    assert_eq!(kind(view.host_read::<T>()), ErrorKind::Layout, "{label}");
    assert_eq!(
        kind(matrix.expand(&[2, 4, 3]).unwrap().host_read::<T>()),
        ErrorKind::Layout,
        "{label}"
    );

    // A borrow taken earlier keeps its bytes when the owner's handle is rebound.
    let (mut owner, values) = base(&[4], dtype);
    let held = owner.host_read::<T>().map(|read| read.as_slice().to_vec());
    if is(dtype, &F32_DTYPE) {
        let read = owner.host_read::<f32>().unwrap();
        owner.fill_(1.0).unwrap();
        assert_eq!(read.as_slice(), small(4, false).as_slice());
        assert_eq!(owner.to_vec::<f32>().unwrap(), [1.0; 4]);
    }

    assert_eq!(
        held.unwrap(),
        expected::<T>(&values, &[4], dtype),
        "{label}"
    );
}

#[test]
fn reads_match_for_every_dtype_shape_window_and_strided_view() {
    each_dtype!(check_reads);
}

#[test]
fn a_wrong_element_type_is_refused_as_dtype_by_both_reads_even_when_empty() {
    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
        &BOOL_DTYPE,
        &I8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &I128_DTYPE,
        &U8_DTYPE,
        &U16_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &U128_DTYPE,
    ] {
        for shape in [&[3][..], &[0], &[]] {
            let (tensor, _) = base(shape, dtype);
            let label = format!("{:?} {shape:?}", dtype.identity());

            if is(dtype, &F32_DTYPE) {
                assert_eq!(kind(tensor.to_vec::<i64>()), ErrorKind::Dtype, "{label}");
                assert_eq!(kind(tensor.host_read::<i64>()), ErrorKind::Dtype, "{label}");
                assert_eq!(kind(tensor.to_vec::<Bool>()), ErrorKind::Dtype, "{label}");
            } else {
                assert_eq!(kind(tensor.to_vec::<f32>()), ErrorKind::Dtype, "{label}");
                assert_eq!(kind(tensor.host_read::<f32>()), ErrorKind::Dtype, "{label}");
            }

            // The wrong type is refused for a strided view too, before any gather.
            if shape.len() == 1 && shape[0] == 3 {
                let view = tensor.unsqueeze(1).unwrap().expand(&[3, 2]).unwrap();
                let wrong = if is(dtype, &I64_DTYPE) {
                    kind(view.to_vec::<f32>())
                } else {
                    kind(view.to_vec::<i64>())
                };
                assert_eq!(wrong, ErrorKind::Dtype, "{label}");
            }
        }
    }
}

#[test]
fn a_failed_producer_fails_both_reads_with_its_kind_and_repeats_without_state() {
    let table = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let bad = Tensor::from_slice(&[0i64, 7]).unwrap();
    let pending = table.gather(0, &bad).unwrap();

    for _ in 0..2 {
        assert_eq!(kind(pending.to_vec::<f32>()), ErrorKind::Index);
        assert_eq!(kind(pending.host_read::<f32>()), ErrorKind::Index);
        assert_eq!(
            kind(pending.contiguous().unwrap().to_vec::<f32>()),
            ErrorKind::Index
        );
    }

    // A strided view of the failed value, and an iterator item over it, fail the same way.
    let view = pending.unsqueeze(1).unwrap().expand(&[2, 2]).unwrap();
    assert_eq!(kind(view.to_vec::<f32>()), ErrorKind::Index);
    assert_eq!(
        kind(view.iter().next().unwrap().to_vec::<f32>()),
        ErrorKind::Index
    );

    // The refusal by layout comes first and does not evaluate the deferred producer.
    assert_eq!(kind(view.host_read::<f32>()), ErrorKind::Layout);

    // A good producer beside it still reads.
    let good = table
        .gather(0, &Tensor::from_slice(&[1i64, 0]).unwrap())
        .unwrap();
    assert_eq!(good.to_vec::<f32>().unwrap(), [2.0, 1.0]);
}

#[test]
fn oversized_logical_read_returns_allocation_error() {
    let scalar = Tensor::scalar(7.0f32).unwrap();
    let length = isize::MAX as usize / size_of::<f32>() + 1;
    let expanded = scalar.expand(&[length]).unwrap();
    assert_eq!(expanded.numel(), length);
    assert_eq!(expanded.layout().byte_strides(), &[0]);
    assert_eq!(
        expanded.layout().address_span(),
        Some((0, size_of::<f32>()))
    );

    // Only one scalar is stored. The result cannot fit in a Vec<f32>, so
    // observation must return without allocating the result or visiting the logical extent.
    for _ in 0..2 {
        assert_eq!(kind(expanded.to_vec::<f32>()), ErrorKind::Allocation);
    }
    assert_eq!(kind(expanded.to_vec::<i64>()), ErrorKind::Dtype);
    assert_eq!(
        expanded
            .logical_elements::<f32>()
            .unwrap()
            .take(3)
            .collect::<Vec<_>>(),
        [7.0; 3]
    );

    assert_eq!(scalar.to_vec::<f32>().unwrap(), [7.0]);
    assert_eq!(
        scalar.expand(&[3]).unwrap().to_vec::<f32>().unwrap(),
        [7.0; 3]
    );
    assert!(
        scalar
            .expand(&[0])
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .is_empty()
    );

    let packed = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(packed.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        packed.narrow(0, 2, 2).unwrap().to_vec::<f32>().unwrap(),
        [3.0, 4.0]
    );
}
