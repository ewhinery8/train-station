//! R03.03b01c: F16 and BF16 `add`, `sub` and `mul` consumers the validation harness does not
//! observe: the in-place forms round the promoted result once and keep the handle, its aliases
//! and the gradient state, a gradient request names exactly the slots that need one, one leaf
//! used on both sides accumulates both partials in the half, and a worker budget of one or four
//! gives the same bits over a large tail-bearing tensor. Every expectation is staged through the
//! F32 kernels (widen, combine, narrow once), which share no code with the half kernels.
#![allow(clippy::min_ident_chars)]

mod common;
mod forward;
mod gradients;
mod in_place;
mod shape_support;
mod shapes;
