use super::{MAX_COLD_PROCESSES_PER_BLOCK, cold_sample_count};

#[test]
fn process_cold_batches_fit_the_unchanged_minimum_with_fresh_processes() {
    assert_eq!(cold_sample_count(20_000_000, 12_900_000), 4);
    assert_eq!(cold_sample_count(20_000_000, 45_000_000), 1);
    assert_eq!(
        cold_sample_count(20_000_000, 1),
        MAX_COLD_PROCESSES_PER_BLOCK
    );
}
