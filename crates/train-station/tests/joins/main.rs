//! R03.03g05 (join half): `concatenate` and `stack` against independent position maps:
//! dtype domain and the no-promotion scope decision, dim ranges, empty operands,
//! heap-rank shapes, snapshot independence and the per-input gradient split.
mod common;
mod domain;
mod inner_runs;
mod row_bands;
mod row_probe;
mod snapshot;
mod values_and_gradients;
