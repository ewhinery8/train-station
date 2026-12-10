//! Reference worker process: serves native LibTorch recipes over the length-delimited stdio
//! protocol.

use train_station_validation::{ValidationError, worker};

fn main() -> Result<(), ValidationError> {
    worker::run_reference()
}
