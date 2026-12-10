//! Helpers the child modules share: the untouched-store check and the parameter snapshot.

use train_station_examples::store::Parameters;

use crate::support::bits;

pub(super) fn assert_untouched(store: &Parameters, before: &[Vec<u32>]) {
    assert!(
        store.gradients().iter().all(Option::is_none),
        "a failed call publishes no gradient"
    );
    let now: Vec<Vec<u32>> = store.parameters().iter().map(bits).collect();
    assert_eq!(now, before, "a failed call changes no parameter");
}

pub(super) fn snapshot(store: &Parameters) -> Vec<Vec<u32>> {
    store.parameters().iter().map(bits).collect()
}
