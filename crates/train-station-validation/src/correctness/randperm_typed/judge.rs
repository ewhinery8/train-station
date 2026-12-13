//! Distribution judge for a `randperm` outcome whose payload is not compared bit for bit
//! (another library's shuffle). The output must be an exact bijection of `0..n`. A population
//! large enough to resolve it must also have position/value statistics inside the window of the
//! uniform permutation law: split the positions and the values into 16 buckets each; for a
//! uniform permutation the number of positions of bucket `a` holding a value of bucket `b` is
//! hypergeometric with mean `p * v / n` and variance `p * v * (n - p) * (n - v) / (n^2 (n - 1))`
//! for bucket sizes `p` and `v`. The identity, a reversal and a block-sorted output fail it; this
//! is sanity evidence for a different shuffle, never a payload comparison.
use crate::correctness::randperm_typed::oracle::LAYOUT_LIMIT;
use crate::worker::WorkerOutcome;

/// Populations from this size are checked against the bucket windows.
const WINDOW_COUNT: u64 = 65_536;

/// Buckets of the positions and of the values.
const BUCKETS: u64 = 16;

/// Standard errors of a cell count accepted around its expectation (a false alarm has
/// probability below 1e-11 per cell).
const STANDARD_ERRORS: f64 = 7.0;

/// The first index of bucket `index`: `ceil(index * count / buckets)`.
fn bucket_start(index: u64, count: u64) -> u64 {
    (u128::from(index) * u128::from(count)).div_ceil(u128::from(BUCKETS)) as u64
}

fn bucket_of(index: u64, count: u64) -> usize {
    (u128::from(index) * u128::from(BUCKETS) / u128::from(count)) as usize
}

pub(super) fn holds(count: u64, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return false;
    };

    if outputs.len() != 1 || count >= LAYOUT_LIMIT {
        return false;
    }

    let bytes = outputs[0].bytes();
    if outputs[0].shape() != [count] || bytes.len() as u64 != count * 8 {
        return false;
    }

    let mut seen = vec![false; count as usize];
    let mut cells = [[0u64; BUCKETS as usize]; BUCKETS as usize];
    for (position, lane) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let value = i64::from_le_bytes(*lane);
        if value < 0 || value as u64 >= count || seen[value as usize] {
            return false;
        }

        seen[value as usize] = true;
        if count >= WINDOW_COUNT {
            cells[bucket_of(position as u64, count)][bucket_of(value as u64, count)] += 1;
        }
    }

    if count < WINDOW_COUNT {
        return true;
    }

    let total = count as f64;
    (0..BUCKETS).all(|row| {
        (0..BUCKETS).all(|column| {
            let positions = (bucket_start(row + 1, count) - bucket_start(row, count)) as f64;
            let values = (bucket_start(column + 1, count) - bucket_start(column, count)) as f64;
            let mean = positions * values / total;
            let variance = positions * values * (total - positions) * (total - values)
                / (total * total * (total - 1.0));

            (cells[row as usize][column as usize] as f64 - mean).abs()
                <= STANDARD_ERRORS * variance.sqrt()
        })
    })
}
