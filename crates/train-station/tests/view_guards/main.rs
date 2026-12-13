//! Typed tracked views, iterator gradients and negative-step views.
//!
//! `slice`, `narrow`, `select`, `index`, `unfold` and iteration preserve all builtin
//! differentiable dtypes through backward. A negative-step `index` is a documented
//! extension of ATen (which rejects nonpositive steps): its views
//! compose with the other operations and route gradients by the logical coordinate map.
mod common;
mod guards;
mod negative;
