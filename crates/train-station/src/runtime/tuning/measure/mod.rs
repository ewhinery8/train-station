//! Paired-sample statistics: median, median absolute deviation and the noise margin.
//!
//! A candidate beats the incumbent only when its median saving exceeds
//! `max(noise_margin_permille of the incumbent median, 2 * the larger MAD)`. Timings
//! already include launch, packing and synchronization (the same span production
//! runs), so no separate switch cost is added.

/// Most samples any phase can hold: the two pair-count limits of the policy.
pub(crate) const MAX_SAMPLES: usize = 128;

/// Median of `values` (mean of the two middle values, rounded down).
pub(crate) fn median(values: &[u32]) -> u32 {
    if values.is_empty() {
        return 0;
    }

    let mut buffer = [0u32; MAX_SAMPLES];
    let sorted = &mut buffer[..values.len().min(MAX_SAMPLES)];
    sorted.copy_from_slice(&values[..sorted.len()]);
    sorted.sort_unstable();
    let middle = sorted.len() / 2;

    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        ((u64::from(sorted[middle - 1]) + u64::from(sorted[middle])) / 2) as u32
    }
}

/// Median absolute deviation about `center`.
pub(crate) fn deviation(values: &[u32], center: u32) -> u32 {
    let mut buffer = [0u32; MAX_SAMPLES];
    let count = values.len().min(MAX_SAMPLES);

    for (slot, value) in buffer.iter_mut().zip(values) {
        *slot = value.abs_diff(center);
    }

    median(&buffer[..count])
}

/// Saturating nanosecond narrowing for sample storage.
#[inline]
pub(crate) fn narrow(nanos: u64) -> u32 {
    u32::try_from(nanos).unwrap_or(u32::MAX)
}

/// Summary of paired (incumbent, candidate) samples.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct Summary {
    pub(crate) baseline: u32,
    pub(crate) candidate: u32,
    pub(crate) noise: u32,
    pub(crate) pairs: u16,
}

impl Summary {
    pub(crate) fn of(pairs: &[(u32, u32)]) -> Self {
        let mut baseline = [0u32; MAX_SAMPLES];
        let mut candidate = [0u32; MAX_SAMPLES];
        let count = pairs.len().min(MAX_SAMPLES);

        for (index, (first, second)) in pairs.iter().take(count).enumerate() {
            baseline[index] = *first;
            candidate[index] = *second;
        }

        let baseline = &baseline[..count];
        let candidate = &candidate[..count];
        let (baseline_median, candidate_median) = (median(baseline), median(candidate));

        Self {
            baseline: baseline_median,
            candidate: candidate_median,
            noise: deviation(baseline, baseline_median).max(deviation(candidate, candidate_median)),
            pairs: count as u16,
        }
    }

    /// Median time saved per call (negative: the candidate is slower).
    #[inline]
    pub(crate) fn saving(&self) -> i64 {
        i64::from(self.baseline) - i64::from(self.candidate)
    }

    /// The improvement that must be exceeded for the candidate to count.
    #[inline]
    pub(crate) fn margin(&self, noise_margin_permille: u16) -> u64 {
        let relative = u64::from(self.baseline) * u64::from(noise_margin_permille) / 1000;
        relative.max(2 * u64::from(self.noise))
    }

    /// The median saving exceeds the margin: the candidate is faster beyond noise.
    #[inline]
    pub(crate) fn wins(&self, noise_margin_permille: u16) -> bool {
        self.pairs > 0 && self.saving() > self.margin(noise_margin_permille) as i64
    }
}

#[cfg(test)]
mod tests;
