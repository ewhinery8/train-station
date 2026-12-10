//! R03.03g10 (materialize and observe half): `contiguous`, `compact`, `iter`, `iter_axis`,
//! `to_vec` and `host_read` over all 17 dtypes, strided/expanded/offset/heap-rank views, empty
//! and rank-0 tensors, host-observation refusals by kind, snapshots and gradients against
//! independent coordinate maps.
mod common;
mod host;
mod iteration;
mod materialize;
mod scalar;
