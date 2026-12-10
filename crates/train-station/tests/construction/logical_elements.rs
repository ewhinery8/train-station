//! Indexed native observations preserve logical order and exact representations.

use train_station::{ErrorKind, F16, IndexSpec, Tensor};

#[allow(clippy::iter_nth_zero)] // Exercise indexed exhaustion separately from next.
pub(super) fn check_indexed_bits(tensor: &Tensor) {
    let expected = tensor.to_vec::<F16>().unwrap();
    assert_eq!(
        tensor.logical_elements::<F16>().unwrap().count(),
        expected.len()
    );
    assert_eq!(
        tensor.logical_elements::<F16>().unwrap().last(),
        expected.last().copied()
    );

    for consumed in 0..=expected.len() {
        for skip in 0..=expected.len() - consumed {
            let mut iterator = tensor.logical_elements::<F16>().unwrap();
            for &value in &expected[..consumed] {
                assert_eq!(iterator.next(), Some(value));
            }
            assert_eq!(iterator.nth(skip), expected.get(consumed + skip).copied());
            let remaining = expected.len().saturating_sub(consumed + skip + 1);
            assert_eq!(iterator.len(), remaining);
            assert_eq!(iterator.size_hint(), (remaining, Some(remaining)));
            assert_eq!(
                iterator.last(),
                expected[expected.len() - remaining..].last().copied()
            );
        }
        let mut iterator = tensor.logical_elements::<F16>().unwrap();
        for _ in 0..consumed {
            iterator.next();
        }
        assert_eq!(iterator.count(), expected.len() - consumed);
    }

    let mut iterator = tensor.logical_elements::<F16>().unwrap();
    assert_eq!(iterator.nth(usize::MAX), None);
    assert_eq!(iterator.len(), 0);
    assert_eq!(iterator.next(), None);
    assert_eq!(iterator.nth(0), None);
    assert_eq!(iterator.last(), None);
}

#[test]
fn logical_elements_seek_signed_offset_and_inline_or_heap_rank_views() {
    let bits = [
        0x8000, 0x7e01, 0x7c00, 1, 0xfc00, 0x7bff, 0, 0x7e35, 2, 3, 4, 5,
    ];
    let base = Tensor::from_slice(&bits.map(F16))
        .unwrap()
        .reshape(&[3, 4])
        .unwrap();
    let window = base.narrow(0, 1, 2).unwrap();
    check_indexed_bits(&window);
    let reverse = IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    };
    check_indexed_bits(&window.index(&[reverse, reverse]).unwrap());

    for rank in [8, 9] {
        let mut shape = vec![1; rank];
        shape[0] = 2;
        shape[rank - 1] = 4;
        let packed = window.reshape(&shape).unwrap();
        check_indexed_bits(&packed);
        let transposed = packed.transpose(0, rank as isize - 1).unwrap();
        check_indexed_bits(&transposed);
        check_indexed_bits(&transposed.index(&[reverse]).unwrap());
        check_indexed_bits(&packed.narrow(0, 0, 1).unwrap().expand(&shape).unwrap());
    }
}

#[test]
fn logical_elements_skip_enormous_expansions_and_exhaust_scalar_or_empty_streams() {
    let scalar = Tensor::scalar(F16(0x7e35)).unwrap();
    check_indexed_bits(&scalar);
    check_indexed_bits(&scalar.expand(&[0]).unwrap());

    let length = isize::MAX as usize / size_of::<F16>() + 1;
    let expanded = scalar.expand(&[length]).unwrap();
    let mut iterator = expanded.logical_elements::<F16>().unwrap();
    assert_eq!(iterator.nth(length - 3), Some(F16(0x7e35)));
    assert_eq!(iterator.len(), 2);
    assert_eq!(iterator.next(), Some(F16(0x7e35)));
    assert_eq!(iterator.last(), Some(F16(0x7e35)));
    assert_eq!(expanded.logical_elements::<F16>().unwrap().count(), length);
    assert_eq!(
        expanded.logical_elements::<F16>().unwrap().last(),
        Some(F16(0x7e35))
    );
}

#[test]
fn logical_elements_packed_folds_match_native_slices_and_stepwise_streams() {
    let bits = [0x8000, 0x7e01, 0x7c00, 1, 0xfc00, 0x7bff];
    let packed = Tensor::from_slice(&bits.map(F16)).unwrap();
    let window = packed.narrow(0, 1, 4).unwrap();

    for tensor in [&packed, &window] {
        let fold = |state: u64, value: F16| state.rotate_left(5) ^ u64::from(value.0);
        let expected = tensor
            .host_read::<F16>()
            .unwrap()
            .as_slice()
            .iter()
            .copied()
            .fold(0, fold);
        assert_eq!(
            tensor.logical_elements::<F16>().unwrap().fold(0, fold),
            expected
        );

        let mut iterator = tensor.logical_elements::<F16>().unwrap();
        let stepwise = std::iter::from_fn(|| iterator.next()).fold(0, fold);
        assert_eq!(stepwise, expected);
    }
}

#[test]
fn logical_elements_refuse_dtype_and_realization_errors_at_creation() {
    let table = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let indices = Tensor::from_slice(&[0i64, 7]).unwrap();
    let pending = table.gather(0, &indices).unwrap();

    for _ in 0..2 {
        assert_eq!(
            pending.logical_elements::<i64>().err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            pending.logical_elements::<f32>().err().unwrap().kind(),
            ErrorKind::Index
        );
    }

    let good = table
        .gather(0, &Tensor::from_slice(&[1i64, 0]).unwrap())
        .unwrap();
    assert_eq!(
        good.logical_elements::<f32>().unwrap().collect::<Vec<_>>(),
        [2.0, 1.0]
    );
}
