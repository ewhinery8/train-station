//! A concluded session leaves the production ready cache as a loop keeps it.
//!
//! The pool's take starts at a rotating slot, so a cache holding more blocks of a class
//! than the loop itself needs makes the loop cycle through them and touch a larger
//! working set. Trial blocks return to that cache; a session must not leave them there.

use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, eager, probe, runtime_with, tune,
};

const NUMEL: usize = 1 << 16;

#[test]
fn a_concluded_session_leaves_no_trial_blocks_in_the_ready_cache() {
    let runtime = runtime_with(vec![BASE, FAST], eager());

    for _ in 0..4 {
        probe::<0>(&runtime, NUMEL);
    }

    let steady = runtime.pool().cached_bytes();
    assert!(steady > 0, "the loop's own blocks are cached");

    tune(&runtime, NUMEL, 200);
    assert_eq!(runtime.tuning_stats().measured(), 1);
    probe::<0>(&runtime, NUMEL);
    probe::<0>(&runtime, NUMEL);

    assert!(
        runtime.pool().cached_bytes() <= steady,
        "cached {} after the session, {steady} before it",
        runtime.pool().cached_bytes()
    );
}
