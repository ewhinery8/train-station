//! `eval`, `executable` and `gradient_work`: realization, replay artifacts and captured work.
use crate::common::*;

#[test]
fn eval_realizes_and_returns_the_same_tensor_without_disturbing_gradients() {
    let x = leaf(&[1.0, 2.0]);
    let deferred = x.mul(&plain(&[2.0, 2.0])).unwrap();
    let evaluated = deferred.eval().unwrap();
    assert!(std::ptr::eq(evaluated, &deferred));
    deferred.eval().unwrap();
    assert_eq!(values(&deferred), [2.0, 4.0]);

    // An evaluated history still differentiates, and retention is unaffected.
    deferred.retain_grad().unwrap();
    deferred.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [2.0, 2.0]);
    assert_eq!(gradient(&deferred), [1.0, 1.0]);

    // Ready constructors and untracked tensors evaluate as no-ops.
    plain(&[1.0]).eval().unwrap();
}

#[test]
fn executable_captures_deferred_work_and_refuses_ready_values() {
    let x = plain(&[1.0, 2.0]);
    let ready = x.clone();
    ready.eval().unwrap();
    assert_eq!(kind(ready.executable()), ErrorKind::Execution);

    let deferred = x.mul(&plain(&[3.0, 3.0])).unwrap();
    let artifact = deferred.executable();
    assert!(artifact.is_ok());

    // Capturing is observation only: the tensor still realizes to the same values.
    assert_eq!(values(&deferred), [3.0, 6.0]);
    assert!(artifact.is_ok());
}

#[test]
fn gradient_work_checks_its_inputs_and_gives_unused_tracked_captures_zeros() {
    assert_eq!(kind(Tensor::gradient_work(&[])), ErrorKind::Gradient);

    for dtype in ALL {
        let tensor = Tensor::from_slice(&[1.0f32]).unwrap().cast(dtype).unwrap();
        let outcome = Tensor::gradient_work(&[&tensor]);
        let differentiable = [
            &F32_DTYPE,
            &F64_DTYPE,
            &F16_DTYPE,
            &BF16_DTYPE,
            &C64_DTYPE,
            &C128_DTYPE,
        ]
        .iter()
        .any(|candidate| same(candidate, dtype));
        let label = format!("{:?}", dtype.identity());

        if differentiable {
            outcome.map(drop).expect(&label);
        } else {
            assert_eq!(kind(outcome), ErrorKind::Dtype, "{label}");
        }
    }

    let used = leaf(&[2.0]);
    let skipped = leaf(&[5.0]);
    let (work, receipt) = Tensor::gradient_work(&[&used, &skipped]).unwrap();
    let batch = work.run(|inputs| inputs[0].square()?.sum()).unwrap();
    receipt.backward(batch).unwrap();
    assert_eq!(gradient(&used), [4.0]);
    // Unlike functional `gradients`, a merged tracked capture the body never used is present zero.
    assert_eq!(gradient(&skipped), [0.0]);
}

#[test]
fn a_refused_merge_publishes_nothing_and_a_receipt_pairs_with_its_own_batch() {
    let x = leaf(&[3.0]);
    let (first_work, first_receipt) = Tensor::gradient_work(&[&x]).unwrap();
    let (second_work, second_receipt) = Tensor::gradient_work(&[&x]).unwrap();
    let first = first_work.run(|inputs| inputs[0].sum()).unwrap();
    let second = second_work.run(|inputs| inputs[0].square()?.sum()).unwrap();

    // Crossed receipts and batches are a task mismatch and publish no gradient.
    assert_eq!(kind(first_receipt.backward(second)), ErrorKind::Gradient);
    assert!(x.grad().is_none());
    drop((first, second_receipt));
}
