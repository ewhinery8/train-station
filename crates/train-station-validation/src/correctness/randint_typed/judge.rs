//! Distribution judge for a `randint` outcome whose payload is not compared bit for bit. Every
//! value is an I64 in `[low, high)`, and a population large enough to resolve it has bucket
//! fractions inside a window derived from the declared width, never from the candidate's own
//! unbiased expectation alone. The window is seven binomial standard errors around the unbiased
//! fraction plus the exact skew of the reduction another sampler is known to use: ATen reduces a
//! 32-bit word by a plain `%` for widths below `2^28` and a 64-bit word otherwise, so each residue
//! has `floor(M / width)` or one more representatives of the `M` equally likely words, and a width
//! just above `2^63` favors the low residues about two to one. This is sanity evidence for a
//! different sampler, not a claim that it is unbiased; the exact oracle owns the candidate's bytes.
use crate::correctness::randint_typed::oracle::LAYOUT_LIMIT;
use crate::worker::WorkerOutcome;

/// Populations from this size are checked against the bucket windows.
const BUCKET_COUNT: usize = 65_536;

/// Buckets of the offset range (fewer when the width is smaller).
const BUCKETS: u64 = 16;

/// Standard errors of a bucket fraction accepted around its expectation (a false alarm has
/// probability below 1e-11 per bucket).
const STANDARD_ERRORS: f64 = 7.0;

/// Widths from here up use a 64-bit word in the other sampler, narrower ones a 32-bit word.
const WIDE_WIDTH: u64 = 1 << 28;

/// The first offset of bucket `index` of `buckets` over `[0, width)`: `ceil(index * width / buckets)`.
fn bucket_start(index: u64, buckets: u64, width: u64) -> u64 {
    (u128::from(index) * u128::from(width)).div_ceil(u128::from(buckets)) as u64
}

/// The fraction of the `M` equally likely words another sampler reduces by `% width` that land in
/// the offsets `[start, end)`.
fn reduced_fraction((start, end): (u64, u64), width: u64) -> f64 {
    let words = if width >= WIDE_WIDTH {
        1u128 << 64
    } else {
        1u128 << 32
    };
    let (quotient, remainder) = (words / u128::from(width), words % u128::from(width));
    let extra = u128::from(end)
        .min(remainder)
        .saturating_sub(u128::from(start));
    let representatives = u128::from(end - start) * quotient + extra;

    representatives as f64 / words as f64
}

/// The window of one bucket over `count` samples: the exact skew of the other reduction plus
/// seven standard errors of the larger of the two binomial variances.
fn window(offsets: (u64, u64), width: u64, count: f64) -> (f64, f64) {
    let unbiased = (offsets.1 - offsets.0) as f64 / width as f64;
    let reduced = reduced_fraction(offsets, width);
    let variance = (unbiased * (1.0 - unbiased)).max(reduced * (1.0 - reduced));

    (
        unbiased,
        STANDARD_ERRORS * (variance / count).sqrt() + (reduced - unbiased).abs(),
    )
}

pub(super) fn holds(range: (i64, i64), count: u64, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return false;
    };

    if range.0 >= range.1 || outputs.len() != 1 || count >= LAYOUT_LIMIT {
        return false;
    }

    let bytes = outputs[0].bytes();
    if outputs[0].shape() != [count] || bytes.len() as u64 != count * 8 {
        return false;
    }

    let width = (i128::from(range.1) - i128::from(range.0)) as u64;
    let buckets = width.min(BUCKETS);
    let mut observed = vec![0usize; buckets as usize];
    for lane in bytes.as_chunks::<8>().0 {
        let value = i64::from_le_bytes(*lane);
        if value < range.0 || value >= range.1 {
            return false;
        }
        let offset = (i128::from(value) - i128::from(range.0)) as u64;
        let bucket = (u128::from(offset) * u128::from(buckets) / u128::from(width)) as usize;
        observed[bucket] += 1;
    }
    if (count as usize) < BUCKET_COUNT || buckets < 2 {
        return true;
    }

    observed.iter().enumerate().all(|(index, &seen)| {
        let offsets = (
            bucket_start(index as u64, buckets, width),
            bucket_start(index as u64 + 1, buckets, width),
        );
        let (center, tolerance) = window(offsets, width, count as f64);

        (seen as f64 / count as f64 - center).abs() <= tolerance
    })
}
