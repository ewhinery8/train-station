//! Edge and failure-state audit of composition rows 4-6 (embedding, normalization, recurrent
//! cells): the ids, widths, ranks and groups the f64 reference tests do not reach. A failed
//! call must name its kind, publish no gradient, leave every parameter and running statistic
//! as it was, and leave the same store usable.
#[path = "../support/mod.rs"]
mod support;

mod common;
mod embedding;
mod norm;
mod recurrent;
