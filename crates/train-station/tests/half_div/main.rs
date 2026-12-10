//! R03.03b02c: F16 and BF16 `div` and `div_` consumers the validation harness does not observe:
//! the in-place form rounds the F32 quotient once and keeps the handle, its aliases and the
//! gradient state; a zero divisor, an overflowing and an underflowing quotient give the IEEE
//! class; a gradient request names exactly the slots that need one under a signed seed and a
//! saturating seed; one leaf used on both sides accumulates both partials in the half; and a
//! worker budget of one or four gives the same bits over a large tail-bearing tensor. Every
//! expectation is staged through the F32 kernels (widen, divide, narrow once), which share no
//! code with the half kernels. Mixed integer-half division stays with P3g.
#![allow(clippy::min_ident_chars)]

mod common;
mod forward;
mod gradients;
mod in_place;
mod packed;
mod shape_support;
mod shapes;
