use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::*;

const ELEMENTS: usize = 1 << 18;

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn bad_index() -> Tensor {
    Tensor::from_slice(&[0i64, ELEMENTS as i64]).unwrap()
}

/// A late failure (an index found bad at realization) publishes nothing: the value fails
/// the same way for every observer, no gradient is published, a healthy sibling and the
/// leaf are unchanged, the runtime keeps working and every byte returns to the pool.
#[test]
fn a_late_failure_publishes_nothing_and_retires_every_byte() {
    let runtime = runtime();
    runtime.enter(|| {
        let live = || runtime.memory_stats().requested_live_bytes();
        let x = leaf(&vec![0.5; ELEMENTS]);
        x.eval().unwrap();
        let healthy = x.exp().unwrap();
        healthy.eval().unwrap();
        let baseline = live();

        let failing = x.gather(0, &bad_index()).unwrap().square().unwrap();
        let loss = failing.sum().unwrap();
        assert_eq!(kind(failing.eval()), ErrorKind::Index);
        assert_eq!(kind(failing.host_read::<f32>()), ErrorKind::Index);
        assert_eq!(kind(failing.to_vec::<f32>()), ErrorKind::Index);
        assert_eq!(kind(loss.backward()), ErrorKind::Index);
        assert!(x.grad().is_none(), "a failed pass publishes no gradient");
        assert_eq!(values(&healthy)[0], 0.5f32.exp());
        drop((failing, loss));
        assert_eq!(live(), baseline, "a failed value holds no pool bytes");

        // The same runtime and leaf then train normally.
        let good = x.sum().unwrap();
        good.backward().unwrap();
        assert_eq!(gradient(&x)[..2], [1.0, 1.0]);
        assert_eq!(gradient(&x).len(), ELEMENTS);
    });
}

/// A panic between forward and backward (user code unwinding through a recorded graph)
/// retires the graph's saves and leaves the shared leaf recordable and unchanged.
#[test]
fn an_unwind_through_a_recorded_graph_retires_its_saves() {
    let runtime = runtime();
    runtime.enter(|| {
        let live = || runtime.memory_stats().requested_live_bytes();
        let x = leaf(&vec![0.5; ELEMENTS]);
        x.eval().unwrap();
        let baseline = live();

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let loss = x.exp().unwrap().square().unwrap().sum().unwrap();
            loss.eval().unwrap();
            assert!(live() > baseline, "the graph holds its saves");
            panic!("user code fails before backward");
        }));
        assert!(outcome.is_err());
        assert_eq!(live(), baseline, "unwinding drops the graph and its saves");
        assert!(x.grad().is_none());

        let loss = x.square().unwrap().sum().unwrap();
        loss.backward().unwrap();
        assert_eq!(gradient(&x)[0], 1.0);
    });
}

/// Values built under a runtime outlive its handle: ready and deferred values still read,
/// a failing deferred value still fails with its kind, and nothing blocks or panics. There
/// is no cancellation or deadline API; work that has been requested completes or fails.
#[test]
fn values_outlive_the_runtime_handle_and_failures_stay_failures() {
    let runtime = runtime();
    let (ready, deferred, failing) = runtime.enter(|| {
        let ready = plain(&[1.0, 2.0]);
        let deferred = ready.add(&ready).unwrap();
        let failing = Tensor::ones(&[2])
            .unwrap()
            .gather(0, &Tensor::from_slice(&[2i64]).unwrap());
        (ready, deferred, failing.unwrap())
    });
    drop(runtime);
    assert_eq!(values(&ready), [1.0, 2.0]);
    assert_eq!(values(&deferred), [2.0, 4.0]);
    assert_eq!(kind(failing.to_vec::<f32>()), ErrorKind::Index);
    assert_eq!(kind(failing.to_vec::<f32>()), ErrorKind::Index);
}
