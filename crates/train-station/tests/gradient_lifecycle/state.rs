//! `grad`, `zero_grad` and `gradients`: absent versus zero, accumulation and snapshots.
use crate::common::*;

#[test]
fn a_gradient_is_absent_until_a_pass_publishes_it() {
    let x = leaf(&[1.0, 2.0]);
    let unused = leaf(&[5.0]);
    assert!(x.grad().is_none());
    assert!(plain(&[1.0]).grad().is_none());

    x.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [2.0, 4.0]);
    // A tracked leaf the pass never reached stays absent, not zero.
    assert!(unused.grad().is_none());
    // An untracked operand has no slot at all.
    assert!(plain(&[1.0]).grad().is_none());
}

#[test]
fn a_zero_seed_publishes_present_zeros_and_zero_grad_returns_to_absent() {
    let x = leaf(&[1.0, 2.0]);
    x.square()
        .unwrap()
        .backward_with(seeded(plain(&[0.0, 0.0])))
        .unwrap();
    assert_eq!(gradient(&x), [0.0, 0.0]);

    x.zero_grad().unwrap();
    assert!(x.grad().is_none());
    x.zero_grad().unwrap();

    // A cleared slot starts the next accumulation from nothing.
    x.mul(&plain(&[3.0, 3.0]))
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(gradient(&x), [3.0, 3.0]);
}

#[test]
fn passes_accumulate_and_a_taken_snapshot_keeps_its_bytes() {
    let x = leaf(&[1.0, 2.0]);
    let first = x.mul(&plain(&[2.0, 2.0])).unwrap().sum().unwrap();
    first.backward_with(retain()).unwrap();
    let snapshot = x.grad().unwrap();

    first.backward_with(retain()).unwrap();
    assert_eq!(gradient(&x), [4.0, 4.0]);
    assert_eq!(values(&snapshot), [2.0, 2.0]);

    x.zero_grad().unwrap();
    assert!(x.grad().is_none());
    assert_eq!(values(&snapshot), [2.0, 2.0]);
}

#[test]
fn a_clone_shares_the_slot_and_a_host_write_keeps_the_gradient_and_leaves_the_old_clone_stale() {
    let mut x = leaf(&[1.0, 2.0]);
    let clone = x.clone();
    x.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&clone), [2.0, 4.0]);
    clone.zero_grad().unwrap();
    assert!(x.grad().is_none());

    x.square().unwrap().sum().unwrap().backward().unwrap();
    let kept = x.grad().unwrap();
    {
        let _guard = no_grad();
        x.host_write::<f32, _>(|data| data[0] = 9.0).unwrap();
    }
    // The written identity keeps its published gradient; the snapshot is intact.
    assert_eq!(gradient(&x), [2.0, 4.0]);
    assert_eq!(values(&kept), [2.0, 4.0]);
    // The earlier clone belongs to the previous generation.
    assert!(clone.grad().is_none());
    assert_eq!(kind(clone.zero_grad()), ErrorKind::Gradient);
    x.zero_grad().unwrap();
    assert!(x.grad().is_none());
}

#[test]
fn functional_gradients_leave_slots_alone_and_report_unused_inputs_as_absent() {
    let x = leaf(&[1.0, 2.0]);
    let unused = leaf(&[4.0]);
    let untracked = plain(&[1.0, 1.0]);
    let loss = x.square().unwrap().sum().unwrap();

    let result = Tensor::gradients(
        &[&loss],
        &[&x, &unused, &untracked],
        GradientOptions::default(),
    )
    .unwrap();
    assert_eq!(values(result[0].as_ref().unwrap()), [2.0, 4.0]);
    assert!(result[1].is_none());
    assert!(result[2].is_none());
    assert!(x.grad().is_none());
    assert!(unused.grad().is_none());

    // The default retains history, so the same output can be differentiated again or run.
    let again = Tensor::gradients(&[&loss], &[&x], GradientOptions::default()).unwrap();
    assert_eq!(values(again[0].as_ref().unwrap()), [2.0, 4.0]);
    loss.backward().unwrap();
    assert_eq!(gradient(&x), [2.0, 4.0]);
    assert_eq!(
        kind(Tensor::gradients(
            &[&loss],
            &[&x],
            GradientOptions::default()
        )),
        ErrorKind::Gradient
    );
}

#[test]
fn functional_gradients_check_seeds_and_sum_repeated_outputs() {
    let x = leaf(&[1.0, 2.0]);
    let output = x.square().unwrap();

    let missing = Tensor::gradients(&[&output], &[&x], GradientOptions::default());
    assert_eq!(kind(missing), ErrorKind::Gradient);
    let wrong_shape = GradientOptions::new()
        .with_seeds(vec![plain(&[1.0])])
        .with_create_graph(false);
    assert_eq!(
        kind(Tensor::gradients(&[&output], &[&x], wrong_shape)),
        ErrorKind::Shape
    );
    let wrong_count = GradientOptions::new()
        .with_seeds(vec![plain(&[1.0, 1.0]), plain(&[1.0, 1.0])])
        .with_create_graph(false);
    assert!(Tensor::gradients(&[&output], &[&x], wrong_count).is_err());
    let wide = GradientOptions::new()
        .with_seeds(vec![plain(&[1.0, 1.0]).cast(&F64_DTYPE).unwrap()])
        .with_create_graph(false);
    assert_eq!(
        kind(Tensor::gradients(&[&output], &[&x], wide)),
        ErrorKind::Dtype
    );

    // Refusals consumed nothing; two roots sum their contributions.
    let seeds = GradientOptions::new()
        .with_seeds(vec![plain(&[1.0, 1.0]), plain(&[2.0, 0.0])])
        .with_create_graph(false);
    let result = Tensor::gradients(&[&output, &output], &[&x], seeds).unwrap();
    assert_eq!(values(result[0].as_ref().unwrap()), [6.0, 4.0]);
}
