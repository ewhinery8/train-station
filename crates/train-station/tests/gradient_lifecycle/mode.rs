//! Recording follows the newest live synchronous scope, regardless of drop order.

use std::cell::RefCell;
use std::panic::catch_unwind;
use std::sync::mpsc::{Sender, channel};

use train_station::{GradGuard, is_grad_enabled, set_grad_enabled};

use crate::common::{ErrorKind, enable_grad, gradient, kind, leaf, no_grad};

fn assert_recording(enabled: bool) {
    assert_eq!(is_grad_enabled(), enabled);
    let source = leaf(&[2.0]);
    let output = source.square().unwrap().sum().unwrap();
    assert_eq!(output.tracks_grad(), enabled);
    assert!(source.tracks_grad());

    if enabled {
        output.backward().unwrap();
        assert_eq!(gradient(&source), [4.0]);
    } else {
        assert_eq!(kind(output.backward()), ErrorKind::Gradient);
        assert!(source.grad().is_none());
    }
}

fn enter_scope(enabled: bool, use_setter: bool) -> GradGuard {
    if use_setter {
        set_grad_enabled(enabled)
    } else if enabled {
        enable_grad()
    } else {
        no_grad()
    }
}

#[test]
fn grad_mode_tracks_last_live_guard() {
    assert_recording(true);
    for modes in 0..16 {
        let enabled: [bool; 4] = std::array::from_fn(|index| modes & (1 << index) != 0);
        for encoded_order in 0..256 {
            let order: [usize; 4] = std::array::from_fn(|index| (encoded_order >> (2 * index)) & 3);
            let mut sorted = order;
            sorted.sort_unstable();
            if sorted != [0, 1, 2, 3] {
                continue;
            }

            let mut guards: [Option<GradGuard>; 4] = std::array::from_fn(|index| {
                let guard = enter_scope(enabled[index], index % 2 == 0);
                assert_recording(enabled[index]);
                Some(guard)
            });

            for index in order {
                drop(guards[index].take());
                let expected = guards
                    .iter()
                    .rposition(Option::is_some)
                    .is_none_or(|newest| enabled[newest]);
                assert_recording(expected);

                // Reuse a freed slot while other guards are still live.
                let replacement = set_grad_enabled(!expected);
                assert_recording(!expected);
                drop(replacement);
                assert_recording(expected);
            }
        }
    }

    check_unwind();
    check_thread_isolation();
    assert_recording(true);
}

fn check_unwind() {
    for enabled in [false, true] {
        let baseline = set_grad_enabled(enabled);
        for drop_older in [false, true] {
            let result = catch_unwind(|| {
                let older = enter_scope(!enabled, false);
                assert_recording(!enabled);
                let _newer = set_grad_enabled(enabled);
                assert_recording(enabled);
                if drop_older {
                    drop(older);
                    assert_recording(enabled);
                }
                panic!("unwind recording scopes");
            });

            assert!(result.is_err());
            assert_recording(enabled);
        }

        drop(baseline);
        assert_recording(true);
    }
}

fn check_thread_isolation() {
    let outer = no_grad();
    assert_recording(false);
    let (ready, wait_ready) = channel();
    let (release, wait_release) = channel();

    let worker = std::thread::spawn(move || {
        assert_recording(true);
        let older = no_grad();
        assert_recording(false);
        let newer = enable_grad();
        assert_recording(true);
        drop(older);
        assert_recording(true);
        ready.send(()).unwrap();
        wait_release.recv().unwrap();
        drop(newer);
        assert_recording(true);
    });

    wait_ready.recv().unwrap();
    let isolated = !is_grad_enabled();
    release.send(()).unwrap();
    worker.join().unwrap();

    assert!(isolated);
    assert_recording(false);
    drop(outer);
    assert_recording(true);
}

struct TeardownScopes {
    guards: [Option<GradGuard>; 4],
    observed: Sender<Vec<bool>>,
}

impl Drop for TeardownScopes {
    fn drop(&mut self) {
        let mut modes = vec![is_grad_enabled()];
        for index in [1, 3, 0, 2] {
            drop(self.guards[index].take());
            modes.push(is_grad_enabled());
        }

        let guard = no_grad();
        modes.push(is_grad_enabled());
        drop(guard);
        modes.push(is_grad_enabled());
        self.observed.send(modes).unwrap();
    }
}

#[test]
fn grad_guards_restore_modes_during_thread_local_teardown() {
    thread_local! {
        static GUARDS: RefCell<Option<TeardownScopes>> = const { RefCell::new(None) };
    }

    let (observed, results) = channel();
    let worker = std::thread::spawn(move || {
        // Register this destructor before the mode registry is initialized. A
        // drop-bearing registry would then be destroyed before these guards.
        GUARDS.with(|slot| {
            *slot.borrow_mut() = Some(TeardownScopes {
                guards: std::array::from_fn(|index| Some(set_grad_enabled(index % 2 != 0))),
                observed,
            });
        });
    });
    worker.join().unwrap();

    assert_eq!(
        results.recv().unwrap(),
        [true, true, false, false, true, false, true]
    );
    assert_recording(true);
}
