//! Candidate worker process: serves typed Train Station operation calls over the length-delimited
//! stdio protocol.

use train_station_validation::{ValidationError, worker};

fn main() -> Result<(), ValidationError> {
    worker::run_candidate()
}
