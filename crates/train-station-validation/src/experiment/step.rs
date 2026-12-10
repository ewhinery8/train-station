//! Untimed stage diagnostics for whole-step fixed-cost sizing.

use std::cell::Cell;
use std::io::Write;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Phase {
    Forward,
    Loss,
    Backward,
    Update,
}

thread_local! {
    static COUNTS: Cell<Option<[u64; 4]>> = const { Cell::new(None) };
}

pub(crate) fn complete(phase: Phase) {
    if let Some(mut counts) = COUNTS.get() {
        counts[phase as usize] += 1;
        COUNTS.set(Some(counts));
    }
}

pub(crate) fn with_stages<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(Option<[u64; 4]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COUNTS.set(self.0);
        }
    }
    let _restore = Restore(COUNTS.replace(Some([0; 4])));
    let result = body();
    let [forward, loss, backward, update] = COUNTS.get().unwrap();

    writeln!(
        std::io::stderr().lock(),
        "B3G_STAGES forward={forward} loss={loss} backward={backward} update={update}"
    )
    .expect("stage diagnostic receipt must be writable");

    result
}
