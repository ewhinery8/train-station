//! Named operations. Each op owns inference, Tensor methods, and kernels.
//!
//! Every `ops/<name>/` directory uses the same layout:
//!
//! - `mod.rs`: the operation type, inference, Tensor methods, installation and the public
//!   re-exports of its kernel types.
//! - `kernels/`: compute kernels, one file per dtype family (`cpu.rs` for the primary float
//!   path, then `f64.rs`, `half.rs`, `int.rs`, `complex.rs` and ISA specializations).
//! - `forward/`: forward-pass drivers, when the forward pass needs more than `mod.rs`.
//! - `backward/`: gradient (VJP and adjoint) implementations.
//! - `tests/`: unit tests, declared with `#[cfg(test)] mod tests;`.
//! - Other files at the op root hold op-specific support such as `options.rs` or `shape.rs`.
//!
//! Code shared by several ops lives in `shared/`, grouped by family (`lanes/`, `math/`,
//! `drivers/`, `canonical/`, ...).

mod abs;
mod acos;
mod acosh;
mod add;
mod addcdiv;
mod addcmul;
mod all;
mod any;
mod arange;
mod argmax;
mod argmin;
mod asin;
mod asinh;
mod atan;
mod atan2;
mod atanh;
mod bitwise_and;
mod bitwise_not;
mod bitwise_or;
mod bitwise_xor;
mod bmm;
mod cast;
mod clamp;
mod compact;
mod concatenate;
mod conv;
mod copy;
mod cos;
mod cosh;
mod cross_entropy;
mod cumprod;
pub(crate) mod cumsum;
mod div;
mod div_floor;
mod div_trunc;
mod eq;
mod erf;
mod erfc;
mod exp;
mod exp2;
mod expm1;
mod exports;
mod fill;
mod fmod;
mod gather;
mod ge;
mod gelu;
mod gt;
mod index;
mod index_select;
pub(crate) mod install;
mod int_install;
mod isfinite;
mod isinf;
mod isnan;
pub(crate) mod layer_norm;
mod le;
mod leaky_relu;
mod lerp;
mod linear;
mod linspace;
mod log;
mod log10;
mod log1p;
mod log2;
mod log_softmax;
mod logaddexp;
mod logical_and;
mod logical_not;
mod logical_or;
mod logsumexp;
mod lt;
mod masked_fill;
mod masked_scatter;
pub(crate) mod masked_select;
pub(crate) mod matmul;
mod max;
mod maximum;
pub(crate) mod mean;
mod min;
mod minimum;
mod mul;
mod multi_head_attention;
mod ne;
mod neg;
mod norm;
mod normal;
mod pow;
mod product;
mod randint;
mod randperm;
mod reciprocal;
mod relu;
mod remainder;
mod rms_norm;
mod rsqrt;
mod scaled_dot_product_attention;
mod scatter;
mod scatter_add;
mod select;
pub(crate) mod shared;
mod shift_left;
mod shift_right;
mod sigmoid;
mod sign;
mod silu;
mod sin;
mod sinh;
pub(crate) mod softmax;
mod sqrt;
mod square;
mod stack;
mod std_dev;
mod sub;
pub(crate) mod sum;
mod tan;
mod tanh;
mod unfold;
pub(crate) mod uniform;
pub(crate) mod var;
mod where_cond;

#[cfg(test)]
mod tests;

pub use exports::*;

pub(crate) use add::scalar_rhs::ScalarBits;
#[cfg(feature = "validation")]
pub(crate) use conv::with_nchw_run_packing;
pub(crate) use copy::{CopyF32, CopyF64, CopyHost};
#[cfg(test)]
pub(crate) use index::AssignIndex;
pub(crate) use index::{IndexAxes, index_adjoint, index_from_axes};
pub(crate) use select::select_layout;
#[cfg(feature = "validation")]
pub(crate) use shared::native_pack::with_native_packing;
pub(crate) use unfold::{WindowAdjoint, unfold_adjoint};
