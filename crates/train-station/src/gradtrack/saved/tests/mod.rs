use super::{SavedAttributes, SavedState};
use crate::consist::Consist;

#[test]
fn empty_saves_have_no_shared_allocation_even_when_retained() {
    let saves = SavedState::new(Consist::Empty, SavedAttributes::Unit);
    assert!(saves.values.is_none());
    let retained = saves.clone();
    assert!(retained.values.is_none());
    assert!(retained.values().is_empty());
}
