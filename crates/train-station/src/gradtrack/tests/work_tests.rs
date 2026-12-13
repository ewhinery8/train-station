//! Critical ownership, generation and transactional multi-root contracts.
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::gradtrack::GradientMerge;
use crate::runtime::CpuExecutionOptions;
use crate::{ErrorKind, Runtime, Tensor, TensorError};

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec().unwrap()
}

fn gradient(tensor: &Tensor) -> Vec<f32> {
    values(&tensor.grad().unwrap())
}

#[test]
fn two_thread_matmul_square_sum_matches_direct_and_analytic() {
    let x = leaf(&[1., 2., 3., 4.]).reshape(&[2, 2]).unwrap();
    let w = leaf(&[2., -1., 1., 3.]).reshape(&[2, 2]).unwrap();
    x.retain_grad().unwrap();
    w.retain_grad().unwrap();
    let (work, receipt) = Tensor::gradient_work(&[&x, &w]).unwrap();
    let batch = std::thread::spawn(move || {
        work.run(|inputs| inputs[0].matmul(&inputs[1])?.square()?.sum())
    })
    .join()
    .unwrap()
    .unwrap();
    receipt.backward(batch).unwrap();

    let dx = gradient(&x);
    let dw = gradient(&w);
    assert_eq!(dx, [6., 38., 22., 74.]);
    assert_eq!(dw, [68., 64., 96., 92.]);

    x.zero_grad().unwrap();
    w.zero_grad().unwrap();

    // Their reshape history was consumed; compare on independent leaves.
    let first = leaf(&[1., 2., 3., 4.]).reshape(&[2, 2]).unwrap();
    let second = leaf(&[2., -1., 1., 3.]).reshape(&[2, 2]).unwrap();
    first.retain_grad().unwrap();
    second.retain_grad().unwrap();

    first
        .matmul(&second)
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(gradient(&first), dx);
    assert_eq!(gradient(&second), dw);
}

#[test]
fn repeated_and_ancestor_descendant_captures_share_one_pass() {
    let x = leaf(&[2., 3.]);
    let y = x.square().unwrap();
    y.retain_grad().unwrap();
    let (work, receipt) = Tensor::gradient_work(&[&x, &y, &x]).unwrap();
    let batch = work
        .run(|inputs| inputs[0].add(&inputs[1])?.add(&inputs[2])?.sum())
        .unwrap();
    receipt.backward(batch).unwrap();

    assert_eq!(gradient(&x), [6., 8.]);
    assert_eq!(gradient(&y), [1., 1.]);
    assert_eq!(
        y.sum().unwrap().backward().unwrap_err().kind(),
        ErrorKind::Gradient
    );
}

#[test]
fn pair_and_capture_order_define_nonassociative_sums() {
    for _ in 0..16 {
        let x = leaf(&[2.]);
        let mut pairs = Vec::new();

        for factor in [1e20f32, -1e20, 1.] {
            let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
            let batch = work
                .run(|inputs| inputs[0].mul(&Tensor::scalar(factor)?)?.sum())
                .unwrap();
            pairs.push((receipt, batch));
        }

        GradientMerge::backward_all(pairs).unwrap();
        assert_eq!(gradient(&x), [1.]);
        x.zero_grad().unwrap();

        let (work, receipt) = Tensor::gradient_work(&[&x, &x, &x]).unwrap();
        let batch = work
            .run(|inputs| {
                inputs[0]
                    .mul(&Tensor::scalar(1e20f32)?)?
                    .add(&inputs[1].mul(&Tensor::scalar(-1e20f32)?)?)?
                    .add(&inputs[2])?
                    .sum()
            })
            .unwrap();
        receipt.backward(batch).unwrap();

        assert_eq!(gradient(&x), [1.]);
    }
}

#[test]
fn stale_before_export_and_after_export_publish_nothing() {
    for mutate_first in [true, false] {
        let mut x = leaf(&[2.]);
        let y = x.square().unwrap();

        if mutate_first {
            let _guard = crate::no_grad();
            x.add_(&Tensor::scalar(1f32).unwrap()).unwrap();
        }

        let (work, receipt) = Tensor::gradient_work(&[&y]).unwrap();

        if !mutate_first {
            let _guard = crate::no_grad();
            x.add_(&Tensor::scalar(1f32).unwrap()).unwrap();
        }

        let batch = work.run(|inputs| inputs[0].sum()).unwrap();

        assert_eq!(
            receipt.backward(batch).unwrap_err().kind(),
            ErrorKind::Gradient
        );
        assert!(x.grad().is_none());
    }
}

#[test]
fn wrong_task_late_pair_and_mixed_owners_are_atomic() {
    let x = leaf(&[2.]);
    x.sum().unwrap().backward().unwrap();

    let (first, ra) = Tensor::gradient_work(&[&x]).unwrap();
    let (second, rb) = Tensor::gradient_work(&[&x]).unwrap();
    let ba = first.run(|inputs| inputs[0].sum()).unwrap();
    let bb = second.run(|inputs| inputs[0].sum()).unwrap();
    GradientMerge::backward_all(vec![(ra, ba), (rb, bb)]).unwrap();
    assert_eq!(gradient(&x), [3.]);

    let (first, ra) = Tensor::gradient_work(&[&x]).unwrap();
    let (second, rb) = Tensor::gradient_work(&[&x]).unwrap();
    let ba = first.run(|inputs| inputs[0].sum()).unwrap();
    let bb = second.run(|inputs| inputs[0].sum()).unwrap();

    assert_eq!(
        GradientMerge::backward_all(vec![(ra, bb), (rb, ba)])
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(gradient(&x), [3.]);

    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    let batch = work.run(|inputs| inputs[0].sum()).unwrap();
    let other = crate::default_runtime().unwrap().fork();
    let (work2, receipt2) = other
        .enter(|| Tensor::gradient_work(&[&leaf(&[3.])]))
        .unwrap();
    let batch2 = other.enter(|| work2.run(|inputs| inputs[0].sum())).unwrap();

    assert_eq!(
        GradientMerge::backward_all(vec![(receipt, batch), (receipt2, batch2)])
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(gradient(&x), [3.]);
}

#[test]
fn worker_panic_error_and_receipt_cancellation_have_no_owner_effect() {
    let x = leaf(&[2.]);
    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    assert!(
        std::thread::spawn(move || work.run(|_| panic!("worker fault")))
            .join()
            .is_err()
    );
    drop(receipt);
    assert!(x.grad().is_none());

    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    assert!(
        work.run(|_| Err(TensorError::new(ErrorKind::Execution, "closure fault")))
            .is_err()
    );
    drop(receipt);
    assert!(x.grad().is_none());

    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    drop(receipt);
    drop(
        std::thread::spawn(move || work.run(|inputs| inputs[0].sum()))
            .join()
            .unwrap()
            .unwrap(),
    );
    assert!(x.grad().is_none());

    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| work.run(|_| panic!("local fault")))).is_err());
    drop(receipt);

    x.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [1.]);
}

#[test]
fn unused_empty_strided_and_untracked_boundaries() {
    let x = leaf(&[1., 2., 3., 4.]);
    let y = x.reshape(&[2, 2]).unwrap().transpose(0, 1).unwrap();
    let empty = leaf(&[]);
    let unused = leaf(&[5.]);
    let constant = Tensor::scalar(2f32).unwrap();

    let (work, receipt) = Tensor::gradient_work(&[&y, &empty, &unused, &constant]).unwrap();
    let batch = work
        .run(|inputs| inputs[0].mul(&inputs[3])?.sum()?.add(&inputs[1].sum()?))
        .unwrap();
    receipt.backward(batch).unwrap();

    assert_eq!(gradient(&x), [2.; 4]);
    assert_eq!(gradient(&empty), []);
    assert_eq!(gradient(&unused), [0.]);
    assert!(constant.grad().is_none());
}

#[test]
fn worker_owners_share_the_existing_executor_and_caller_only_policy() {
    let owner = crate::default_runtime().unwrap().fork();
    owner.enter(|| {
        let x = leaf(&[1.; 4097]);
        let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();
        let catalog = std::sync::Arc::clone(owner.catalog());
        let pool = std::sync::Arc::clone(owner.pool());

        let batch = std::thread::spawn(move || {
            let runtime = Runtime::from_shared(
                catalog,
                pool,
                CpuExecutionOptions::new()
                    .with_max_workers(1)
                    .with_threading(crate::runtime::CpuThreading::CallerOnly),
            )
            .unwrap();
            runtime.enter(|| work.run(|inputs| inputs[0].square()?.sum()))
        })
        .join()
        .unwrap()
        .unwrap();
        receipt.backward(batch).unwrap();

        assert_eq!(gradient(&x), vec![2.; 4097]);
    });
}

#[test]
fn same_thread_run_isolates_owner_and_rejects_foreign_output() {
    let x = leaf(&[2.]);
    let foreign = x.square().unwrap().sum().unwrap();
    let (work, receipt) = Tensor::gradient_work(&[&x]).unwrap();

    assert_eq!(
        work.run(|_| Ok(foreign)).err().unwrap().kind(),
        ErrorKind::Gradient
    );

    drop(receipt);
    assert!(x.grad().is_none());

    x.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [1.]);
}

#[test]
fn sibling_sources_have_deterministic_contribution_order() {
    for _ in 0..16 {
        let x = leaf(&[1.]);
        let first = x.mul(&Tensor::scalar(1e20f32).unwrap()).unwrap();
        let second = x.mul(&Tensor::scalar(-1e20f32).unwrap()).unwrap();
        let third = x.mul(&Tensor::scalar(1f32).unwrap()).unwrap();

        let (work, receipt) = Tensor::gradient_work(&[&first, &second, &third]).unwrap();
        let batch = work
            .run(|inputs| inputs[0].add(&inputs[1])?.add(&inputs[2])?.sum())
            .unwrap();
        receipt.backward(batch).unwrap();

        assert_eq!(gradient(&x), [1.]);
    }
}

#[test]
fn late_wrong_task_batch_preserves_existing_gradients() {
    let x = leaf(&[2.]);
    x.sum().unwrap().backward().unwrap();

    let (good, receipt) = Tensor::gradient_work(&[&x]).unwrap();
    let good = good.run(|inputs| inputs[0].sum()).unwrap();
    let (_, bad_receipt) = Tensor::gradient_work(&[&x]).unwrap();
    let (wrong, _) = Tensor::gradient_work(&[&x]).unwrap();
    let wrong = wrong.run(|inputs| inputs[0].sum()).unwrap();

    assert_eq!(
        GradientMerge::backward_all(vec![(receipt, good), (bad_receipt, wrong)])
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(gradient(&x), [1.]);
}

#[test]
fn merged_gradients_match_independent_f64_finite_differences() {
    let x = leaf(&[-1.25, 0.25, 2.]);
    let y = x.square().unwrap();
    let (work, receipt) = Tensor::gradient_work(&[&y, &x]).unwrap();
    let batch = work.run(|inputs| inputs[0].add(&inputs[1])?.sum()).unwrap();
    receipt.backward(batch).unwrap();

    for (point, actual) in [-1.25f64, 0.25, 2.].into_iter().zip(gradient(&x)) {
        let step = 1. / 1024.;
        let loss = |value: f64| value * value + value;

        let expected = (loss(point + step) - loss(point - step)) / (2. * step);

        assert_eq!(f64::from(actual), expected);
    }
}
