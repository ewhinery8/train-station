use crate::common::*;

#[test]
fn the_join_is_a_fresh_copy_that_later_input_writes_do_not_change() {
    for inner_runs in [false, true] {
        stack_runtime(inner_runs).enter(|| {
            let mut left = typed(1, &[2, 2], &F32_DTYPE);
            let right = typed(2, &[2, 2], &F32_DTYPE);
            let joined = Tensor::concatenate(&[&left, &right], 0).unwrap();
            let stacked: Vec<_> = (0..=2)
                .map(|dim| Tensor::stack(&[&left, &right], dim).unwrap())
                .collect();
            let before = joined.to_vec::<f32>().unwrap();
            let stacked_before: Vec<_> = stacked
                .iter()
                .map(|tensor| tensor.to_vec::<f32>().unwrap())
                .collect();

            left.fill_(-9.0).unwrap();
            assert_eq!(joined.to_vec::<f32>().unwrap(), before);
            for (tensor, before) in stacked.iter().zip(stacked_before) {
                assert_eq!(tensor.to_vec::<f32>().unwrap(), before);
            }
            assert_eq!(left.to_vec::<f32>().unwrap(), [-9.0; 4]);

            // A single compact input is still copied, so the result owns new storage.
            let only = typed(3, &[3], &F32_DTYPE);
            let copy = Tensor::concatenate(&[&only], 0).unwrap();
            let only_read = only.host_read::<f32>().unwrap();
            let copy_read = copy.host_read::<f32>().unwrap();
            assert_ne!(copy_read.as_slice().as_ptr(), only_read.as_slice().as_ptr());
        });
    }
}

#[test]
fn a_refused_join_leaves_every_input_unchanged_and_the_call_repeatable() {
    let left = typed(1, &[2, 3], &F32_DTYPE);
    let ragged = typed(2, &[2, 4], &F32_DTYPE);
    let before = left.to_vec::<f32>().unwrap();

    for _ in 0..3 {
        assert_eq!(
            kind(Tensor::concatenate(&[&left, &ragged], 0)),
            ErrorKind::Shape
        );
        assert_eq!(kind(Tensor::stack(&[&left, &ragged], 0)), ErrorKind::Shape);
    }

    assert_eq!(left.to_vec::<f32>().unwrap(), before);
    let joined = Tensor::concatenate(&[&left, &ragged], 1).unwrap();
    assert_eq!(joined.shape(), &[2, 7]);
}
