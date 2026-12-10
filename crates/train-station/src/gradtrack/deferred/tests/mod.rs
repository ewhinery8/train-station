use super::{BINDINGS, BYTES, DeferredWork};
use crate::Tensor;

#[test]
fn long_pending_chains_cut_without_retaining_dead_roots() {
    let mut work = DeferredWork::default();
    let factor = Tensor::ones(&[17]).unwrap();
    let mut current = Tensor::ones(&[17]).unwrap();

    for _ in 0..1024 {
        current = current.mul(&factor).unwrap();
        work.admit(&current).unwrap();

        assert!(work.bindings <= BINDINGS && work.bytes <= BYTES);
        assert!(work.roots.len() <= BINDINGS && work.walk.is_empty());
    }

    let weak = std::rc::Rc::downgrade(current.value());
    drop(current);
    assert!(weak.upgrade().is_none());

    work.flush().unwrap();
    assert!(work.roots.is_empty());
}
