use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{Capture, PreparationOutcome, PreparationReport};

#[test]
fn reporting_capture_restores_nested_and_unwound_state() {
    let cell = Cell::new(None);
    {
        let outer = Capture::new(&cell);
        let report = PreparationReport::new(PreparationOutcome::Measured, 17);
        cell.set(Some(report));

        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _inner = Capture::new(&cell);
            cell.set(Some(PreparationReport::new(
                PreparationOutcome::Estimate,
                0,
            )));
            panic!("scripted preparation unwind");
        }));
        assert!(unwound.is_err());
        assert_eq!(outer.report(), report);
    }

    assert_eq!(cell.get(), None);
}
