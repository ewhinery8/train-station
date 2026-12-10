//! R03.03g10 (masked half): `masked_select`, `masked_scatter_`, `masked_fill_` and `where_cond`
//! over the dtype domains, byte-nonzero masks, broadcast and heap-rank shapes, state and gradients
//! against independent definitions. The dedicated `masked_fill` and `where_cond` binaries own IEEE
//! bits, kernels and seeds.
mod common;
mod fill_where;
mod gradients;
mod select_scatter;
