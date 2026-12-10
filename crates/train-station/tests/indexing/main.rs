//! R03.03g05 (indexing half): basic `index`/`set_index_`, `index_select`, `gather`, `scatter`
//! and `scatter_add` against independent coordinate references: the host-dtype matrix, the
//! index-dtype and declaration limits, duplicate and oversized-source rules, early versus
//! late guards, heap-rank shapes and per-slot gradient routing.
mod basic_index;
mod common;
mod gather;
mod index_select;
mod scatter_family;
