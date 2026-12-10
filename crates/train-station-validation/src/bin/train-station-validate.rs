//! Controller CLI: runs the `doctor`, `validate`, `benchmark`, `ledger`, `report` and `replay`
//! commands.

use train_station_validation::{ValidationError, worker};

fn main() -> Result<(), ValidationError> {
    worker::run_validate(std::env::args().skip(1))
}
