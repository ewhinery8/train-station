//! Owner-local test observation after real invocation acquisition, before access.
use std::cell::RefCell;
use std::rc::Rc;

use super::super::RipTrack;

type Observer = Rc<dyn Fn(&RipTrack<'_>)>;
#[cfg(feature = "parallel")]
pub(crate) fn fail_next_allocation(pool: &super::super::Pool) {
    pool.arm_alloc_failure();
}
thread_local! {
    static OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

pub(crate) fn bound(frame: &RipTrack<'_>) {
    let observer = OBSERVER.with(|cell| cell.borrow().as_ref().map(Rc::clone));
    if let Some(observer) = observer {
        observer(frame);
    }
}

pub(crate) fn observe<T>(observer: Observer, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<Observer>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OBSERVER.with(|cell| cell.replace(self.0.take()));
        }
    }
    let _restore = Restore(OBSERVER.with(|cell| cell.replace(Some(observer))));
    body()
}

/// Address intervals only; this diagnostic never transfers payload access.
pub(crate) fn regions(frame: &RipTrack<'_>, placements: usize) -> Vec<(usize, usize)> {
    (0..placements)
        .filter_map(|index| {
            // SAFETY: observation queries the immutable placement without access.
            unsafe { frame.region(index) }.map(|(pointer, bytes)| (pointer.addr(), bytes))
        })
        .collect()
}

pub(crate) fn disjoint(left: &[(usize, usize)], right: &[(usize, usize)]) {
    assert!(!left.is_empty() && !right.is_empty());
    for &(start, bytes) in left {
        for &(other, length) in right {
            assert!(start + bytes <= other || other + length <= start);
        }
    }
}
