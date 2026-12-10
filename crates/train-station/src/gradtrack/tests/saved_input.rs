//! The per-edge save lookup is a single forward pass over the saves, not a scan per edge.

use super::super::backhaul::saved_input;
use super::super::{SavedOrigin, SavedValue};
use crate::layout::Layout;

fn save(origin: SavedOrigin) -> SavedValue {
    let ordinal = origin.ordinal();
    SavedValue::from_layout(
        Layout::from_shape(&[ordinal + 1], 4).unwrap(),
        origin,
        crate::dtype::F32_DTYPE.identity(),
    )
}

fn found(saved: &[SavedValue], cursor: &mut usize, ordinal: usize) -> Option<usize> {
    saved_input(saved, cursor, ordinal).map(|value| value.origin().ordinal())
}

#[test]
fn one_pass_finds_every_edge_save_and_skips_absent_ones() {
    let saved: Vec<SavedValue> = [0, 1, 2, 5, 6]
        .into_iter()
        .map(|ordinal| save(SavedOrigin::input(ordinal)))
        .chain([save(SavedOrigin::output(0)), save(SavedOrigin::output(1))])
        .collect();
    let mut cursor = 0;
    let mut previous = 0;
    let looked_up: Vec<Option<usize>> = [0, 2, 3, 4, 5, 6, 9]
        .into_iter()
        .map(|ordinal| {
            let result = found(&saved, &mut cursor, ordinal);
            assert!(
                cursor >= previous && cursor <= saved.len(),
                "cursor only advances"
            );
            previous = cursor;
            result
        })
        .collect();
    assert_eq!(
        looked_up,
        [Some(0), Some(2), None, None, Some(5), Some(6), None]
    );
    assert_eq!(cursor, 5, "stops before the output saves");
}

#[test]
fn a_repeated_edge_ordinal_and_an_empty_save_list_resolve() {
    let saved = [save(SavedOrigin::input(3))];
    let mut cursor = 0;
    assert_eq!(found(&saved, &mut cursor, 3), Some(3));
    assert_eq!(found(&saved, &mut cursor, 3), Some(3));
    assert_eq!(found(&saved, &mut cursor, 4), None);
    let mut cursor = 0;
    assert_eq!(found(&[], &mut cursor, 0), None);
}

#[test]
fn an_output_save_never_answers_an_input_edge() {
    let saved = [save(SavedOrigin::output(0))];
    let mut cursor = 0;
    assert_eq!(found(&saved, &mut cursor, 0), None);
    assert_eq!(cursor, 0);
}
