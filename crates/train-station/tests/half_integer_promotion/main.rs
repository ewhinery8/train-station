//! An integer or Bool with a half gives the half, for the eleven pairwise operations in
//! eager, in-place and fused forms, with `mul` and true `div` reading a single-element second
//! operand's original value as ATen's half kernels do.
#![allow(clippy::min_ident_chars)]
mod forms;
mod original_scalar;
mod promotion;
mod support;
