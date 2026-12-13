//! Private-batch corruption exercises the public merge validation boundary.
use super::*;

#[test]
fn corrupted_count_shape_and_dtype_batches_publish_nothing() {
    for fault in 0..3 {
        let source = Tensor::from_slice(&[2f32, 3.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let (work, receipt) = Tensor::gradient_work(&[&source]).unwrap();
        let mut batch = work.run(|inputs| inputs[0].sum()).unwrap();
        match fault {
            0 => {
                batch.cotangents.clear();
            }
            1 => {
                batch.cotangents[0] =
                    Some(Transfer::capture(&Tensor::scalar(1f32).unwrap()).unwrap());
            }
            _ => {
                batch.cotangents[0] =
                    Some(Transfer::capture(&Tensor::from_slice(&[1f64, 1.]).unwrap()).unwrap());
            }
        }
        assert_eq!(
            receipt.backward(batch).unwrap_err().kind(),
            [ErrorKind::Gradient, ErrorKind::Shape, ErrorKind::Dtype][fault]
        );
        assert!(source.grad().is_none());
    }
}

#[test]
fn generation_checks_cover_unused_captures_and_late_pairs() {
    let mut source = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
    let live = Tensor::scalar(3f32).unwrap().requires_grad(true).unwrap();
    let (work, receipt) = Tensor::gradient_work(&[&source, &live]).unwrap();
    let batch = work.run(|inputs| inputs[1].square()).unwrap();
    {
        let _guard = crate::no_grad();
        source.add_(&Tensor::scalar(1f32).unwrap()).unwrap();
    }
    assert_eq!(
        receipt.backward(batch).unwrap_err().kind(),
        ErrorKind::Gradient
    );
    assert!(source.grad().is_none());
    assert!(live.grad().is_none());
    let (good_work, good_receipt) = Tensor::gradient_work(&[&live]).unwrap();
    let good_batch = good_work.run(|inputs| inputs[0].square()).unwrap();
    let stale = source.clone();
    let (bad_work, bad_receipt) = Tensor::gradient_work(&[&stale]).unwrap();
    let bad_batch = bad_work.run(|inputs| inputs[0].square()).unwrap();
    {
        let _guard = crate::no_grad();
        source.add_(&Tensor::scalar(1f32).unwrap()).unwrap();
    }
    assert_eq!(
        GradientMerge::backward_all(vec![(good_receipt, good_batch), (bad_receipt, bad_batch)])
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
    assert!(live.grad().is_none());
}
