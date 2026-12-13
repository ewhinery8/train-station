//! Transactional publication across deferred compiled and retained contributions.

use std::rc::Rc;

use super::super::graph::{Coupler, TrackNode};
use super::super::{
    BackwardOptions, DifferentiationVTable, SaveRequirements, SaveSet, SavedAttributes, SavedValue,
    TrackRef,
};
use crate::consist::Consist;
use crate::gradtrack::tests::{attach, fail_vjp};
use crate::{ErrorKind, Tensor};

/// A scalar F32 seed whose evaluation fails: an out-of-range gather index is an `Index` error at
/// realization. `sqrt(-1)` served here until `sqrt` became total (IEEE NaN); the property
/// under test (a failing seed is observed before any slot changes) is the same.
fn failing_seed() -> Tensor {
    Tensor::from_slice(&[1.0f32])
        .unwrap()
        .gather(0, &Tensor::from_slice(&[7i64]).unwrap())
        .unwrap()
        .reshape(&[])
        .unwrap()
}

#[test]
fn compiled_contributions_and_existing_retained_slots_roll_back_on_late_failure() {
    let options = crate::runtime::CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(crate::runtime::CpuThreading::CallerOnly);
    let runtime = crate::Runtime::builder()
        .cpu_executor(std::sync::Arc::new(
            crate::runtime::CpuExecutor::try_new(options.clone()).unwrap(),
        ))
        .cpu_execution(options)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let x = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();
        let factor = Tensor::from_iter(std::iter::repeat_n(2.0f32, 1025), &[1025]).unwrap();

        let mut builder = crate::plan::Fusion::builder(&runtime);
        let slots: Vec<_> = [&x, &factor]
            .iter()
            .map(|input| {
                builder
                    .input(crate::operation::TensorSpec::new(
                        input.dtype().identity(),
                        input.layout().clone(),
                        input.device().identity(),
                    ))
                    .unwrap()
            })
            .collect();

        let product = builder.operation(crate::ops::Mul, &slots).unwrap()[0];
        let twice = builder
            .operation(crate::ops::Mul, &[product, slots[1]])
            .unwrap()[0];
        let source = builder.finish(&[twice]).unwrap();

        let compiled = runtime
            .compile(&source, crate::plan::CompileOptions::new())
            .unwrap();
        let output = compiled.apply(&[&x, &factor]).unwrap().remove(0);
        output.retain_grad().unwrap();
        let seed = Tensor::ones(&[1025]).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: true,
            })
            .unwrap();

        let old_leaf = x.grad().unwrap().to_vec::<f32>().unwrap();
        let old_retained = output.grad().unwrap().to_vec::<f32>().unwrap();

        let mut bad = Tensor::ones(&[1025]).unwrap();
        attach(&x, &mut bad, fail_vjp);
        let loss = bad.add(&output).unwrap().sum().unwrap();

        assert_eq!(loss.backward().unwrap_err().kind(), ErrorKind::Gradient);
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), old_leaf);
        assert_eq!(
            output.grad().unwrap().to_vec::<f32>().unwrap(),
            old_retained
        );
    });
}

#[test]
fn deferred_retained_failure_is_realized_before_any_leaf_publication() {
    fn zero(
        _: &dyn std::any::Any,
        request: super::super::RequestedVjp<'_>,
    ) -> Result<Vec<super::super::InputGradient>, crate::TensorError> {
        request
            .demand()
            .ordinals()
            .map(|input_ordinal| {
                Ok(super::super::InputGradient {
                    input_ordinal,
                    gradient: Tensor::zeros(
                        request
                            .saved(super::super::SavedOrigin::input(input_ordinal))
                            .unwrap()
                            .layout()
                            .shape(),
                    )?,
                })
            })
            .collect()
    }

    static RULE: DifferentiationVTable = DifferentiationVTable {
        save: SaveRequirements::NONE,
        edges: SaveSet::all(1),
        vjp: fail_vjp,
        can_defer: || true,
        higher: None,
        requested_save: None,
        requested_vjp: Some(zero),
    };

    let leaf = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
    leaf.backward().unwrap();
    let mut output = Tensor::scalar(5.0f32).unwrap();

    let node = TrackNode::new(
        (
            Consist::One([Coupler::from_ref(leaf.track().unwrap(), 0)]),
            Consist::One([SavedValue::from_layout(
                leaf.layout().clone(),
                super::super::SavedOrigin::input(0),
                leaf.dtype().identity(),
            )]),
            1,
        ),
        (&RULE, SavedAttributes::Unit),
        std::slice::from_ref(&output),
    );

    output.set_track(Some(TrackRef::Node { node, ordinal: 0 }));
    output.retain_grad().unwrap();
    let seed = failing_seed();

    assert_eq!(
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false
            })
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );

    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [1.]);
    assert!(output.grad().is_none());
}

#[test]
fn opaque_requested_callback_observes_failed_cotangent_before_running() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn opaque(
        _: &dyn std::any::Any,
        _: super::super::RequestedVjp<'_>,
    ) -> Result<Vec<super::super::InputGradient>, crate::TensorError> {
        CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(vec![super::super::InputGradient {
            input_ordinal: 0,
            gradient: Tensor::scalar(0.0f32)?,
        }])
    }

    static RULE: DifferentiationVTable = DifferentiationVTable {
        save: SaveRequirements::NONE,
        edges: SaveSet::all(1),
        vjp: fail_vjp,
        can_defer: || false,
        higher: None,
        requested_save: None,
        requested_vjp: Some(opaque),
    };

    let leaf = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
    leaf.backward().unwrap();
    let mut output = [Tensor::scalar(1.0f32).unwrap()];
    let saved = Consist::One([SavedValue::from_layout(
        leaf.layout().clone(),
        super::super::SavedOrigin::input(0),
        leaf.dtype().identity(),
    )]);

    super::super::record_composite(
        (&RULE, SavedAttributes::Unit),
        &[&leaf],
        (saved, &mut output, &[0]),
    );

    output[0].retain_grad().unwrap();
    CALLS.store(0, Ordering::Relaxed);

    output[0]
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(3.0f32).unwrap()),
            retain: true,
        })
        .unwrap();

    assert_eq!(CALLS.swap(0, Ordering::Relaxed), 1);
    let old_leaf = leaf.grad().unwrap();
    let old_retained = output[0].grad().unwrap();
    assert_eq!(old_leaf.to_vec::<f32>().unwrap(), [1.0]);
    assert_eq!(old_retained.to_vec::<f32>().unwrap(), [3.0]);

    let seed = failing_seed();
    assert_eq!(
        output[0]
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false
            })
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
    assert_eq!(CALLS.load(Ordering::Relaxed), 0);
    assert!(Rc::ptr_eq(old_leaf.value(), leaf.grad().unwrap().value()));
    assert!(Rc::ptr_eq(
        old_retained.value(),
        output[0].grad().unwrap().value()
    ));
}

#[test]
fn empty_broadcast_adjoints_observe_failing_seeds_before_slot_changes() {
    let options = crate::runtime::CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(crate::runtime::CpuThreading::CallerOnly);
    let runtime = crate::Runtime::builder()
        .cpu_executor(std::sync::Arc::new(
            crate::runtime::CpuExecutor::try_new(options.clone()).unwrap(),
        ))
        .cpu_execution(options)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for compiled in [false, true] {
            for retained in [false, true] {
                let leaf = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
                leaf.backward().unwrap();
                let empty = Tensor::zeros(&[0]).unwrap();

                let output = if compiled {
                    let mut builder = crate::plan::Fusion::builder(&runtime);
                    let inputs: Vec<_> = [&leaf, &empty]
                        .iter()
                        .map(|input| {
                            builder
                                .input(crate::operation::TensorSpec::new(
                                    input.dtype().identity(),
                                    input.layout().clone(),
                                    input.device().identity(),
                                ))
                                .unwrap()
                        })
                        .collect();

                    let product = builder.operation(crate::ops::Mul, &inputs).unwrap()[0];
                    let sum = builder.operation(crate::ops::Sum, &[product]).unwrap()[0];
                    let source = builder.finish(&[sum]).unwrap();
                    let executable = runtime
                        .compile(&source, crate::plan::CompileOptions::new())
                        .unwrap();

                    let references = [&leaf, &empty];
                    let result = executable.apply(&references).unwrap().remove(0);

                    assert!(
                        executable.explain(&references).unwrap().choice()
                            == crate::plan::Choice::Training
                    );

                    result
                } else {
                    leaf.mul(&empty).unwrap()
                };

                if retained {
                    output.retain_grad().unwrap();
                }

                let seed = if compiled {
                    Tensor::scalar(1.0f32).unwrap()
                } else {
                    Tensor::zeros(&[0]).unwrap()
                };

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: true,
                    })
                    .unwrap();

                let old_leaf = leaf.grad().unwrap();
                let old_retained = output.grad();
                let invalid = failing_seed();

                let seed = if compiled {
                    invalid
                } else {
                    invalid.expand(&[0]).unwrap()
                };

                assert_eq!(
                    output
                        .backward_with(BackwardOptions {
                            seed: Some(seed),
                            retain: false
                        })
                        .unwrap_err()
                        .kind(),
                    ErrorKind::Index,
                    "compiled={compiled}, retained={retained}"
                );

                assert!(std::rc::Rc::ptr_eq(
                    old_leaf.value(),
                    leaf.grad().unwrap().value()
                ));

                match (old_retained, output.grad()) {
                    (Some(old), Some(current)) => {
                        assert!(std::rc::Rc::ptr_eq(old.value(), current.value()))
                    }
                    (None, None) => {}
                    _ => panic!("failed pass changed retained slot"),
                }
            }
        }
    });
}

#[test]
fn stale_clone_missed_the_connection() {
    let mut weights = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let clone = weights.clone();

    weights.sum().unwrap().backward().unwrap();
    let gradient = weights.grad().unwrap();
    let leaf_id = weights.track().unwrap().as_leaf().unwrap().0.leaf_id();
    let generation = weights.track().unwrap().as_leaf().unwrap().1;

    let retained = weights.square().unwrap().sum().unwrap();
    retained
        .backward_with(BackwardOptions {
            seed: None,
            retain: true,
        })
        .unwrap();

    let accumulated = weights.grad().unwrap();

    super::super::dark_territory(|| {
        assert_eq!(
            weights
                .add_(&Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
        assert_eq!(weights.track().unwrap().as_leaf().unwrap().1, generation);
        assert_eq!(weights.to_vec::<f32>().unwrap(), [1.0, 2.0]);
        assert!(Rc::ptr_eq(
            weights.grad().unwrap().value(),
            accumulated.value()
        ));

        weights
            .add_(&Tensor::from_slice(&[3.0f32, 4.0]).unwrap())
            .unwrap();
    });

    assert!(clone.grad().is_none());
    assert_eq!(clone.zero_grad().unwrap_err().kind(), ErrorKind::Gradient);
    assert_eq!(
        weights.track().unwrap().as_leaf().unwrap().0.leaf_id(),
        leaf_id
    );
    assert!(Rc::ptr_eq(
        weights.grad().unwrap().value(),
        accumulated.value()
    ));
    assert_eq!(retained.backward().unwrap_err().kind(), ErrorKind::Gradient);
    assert!(Rc::ptr_eq(
        weights.grad().unwrap().value(),
        accumulated.value()
    ));

    weights.sum().unwrap().backward().unwrap();
    assert_eq!(weights.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 6.0]);
    assert_eq!(gradient.to_vec::<f32>().unwrap(), [1.0, 1.0]);
    assert_eq!(accumulated.to_vec::<f32>().unwrap(), [3.0, 5.0]);
    assert!(clone.grad().is_none());
}

#[test]
#[allow(clippy::print_stdout)]
fn preserved_gradient_storage_retires_at_explicit_reset() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let mut leaf = Tensor::ones(&[17]).unwrap().requires_grad(true).unwrap();
        leaf.square().unwrap().sum().unwrap().backward().unwrap();

        {
            let _guard = crate::no_grad();
            leaf.add_(&Tensor::scalar(1.0f32).unwrap()).unwrap();
        }

        let retained = runtime.memory_stats().requested_live_bytes();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [2.0; 17]);
        leaf.zero_grad().unwrap();
        let reset = runtime.memory_stats().requested_live_bytes();
        assert_eq!(retained - reset, 17 * 4, "one gradient payload survives the update");
        println!("h7_retention\tlength=17\tretained_live={retained}\treset_live={reset}\tgradient_payload=68");

        drop(leaf);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    });

    runtime.trim_memory();
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
}
