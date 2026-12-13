use super::*;

#[test]
fn dispatch_weak_drop_and_long_chain() {
    thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            echo_runtime().enter(|| {
                let input = Tensor::from_slice(&[1.0f32, 2.0]).expect("input");
                let original = Rc::downgrade(input.value());
                let output = input.apply(Echo).expect("apply");
                drop(input);
                assert!(original.upgrade().is_some());
                assert_eq!(output.to_vec::<f32>().expect("realize"), [1.0, 2.0]);
                assert!(original.upgrade().is_none());
                let mut current = Tensor::from_slice(&[9.0f32]).expect("chain seed");
                let seed = Rc::downgrade(current.value());
                for _ in 0..100_000 {
                    current = current.apply(Echo).expect("chain");
                }
                assert!(!current.value().is_ready());
                assert_eq!(current.to_vec::<f32>().expect("long chain"), [9.0]);
                assert!(seed.upgrade().is_none());
            });
        })
        .expect("spawn")
        .join()
        .expect("join");
}

#[test]
fn warm_dispatch_setup_pool_counters() {
    // Cold construction checks out input/output payloads. Warm same-shape adds
    // still checkout a Fresh output each time (47/48 own header reuse policy);
    // after each output drops, requested_live_bytes returns to the input baseline.
    // Arithmetic ownership evidence, not a speed claim.
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");
    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let _ = left
            .add(&right)
            .expect("cold")
            .to_vec::<f32>()
            .expect("eval");
        let baseline = runtime.memory_stats().requested_live_bytes();
        for _ in 0..8 {
            let out = left.add(&right).expect("warm");
            assert_eq!(out.to_vec::<f32>().expect("realize"), [4.0, 6.0]);
            drop(out);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
        }
        let diag = runtime.pool().diagnostics();
        assert!(diag.takes >= 1);
        assert!(diag.returns >= 1);
    });
}
