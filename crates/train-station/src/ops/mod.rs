//! Operation types and the argument types of [`Tensor`](crate::Tensor) methods.
//!
//! Each marker type, such as [`Add`] or [`Matmul`], names one operation for
//! [`Tensor::apply`](crate::Tensor::apply) and the extension contracts in
//! [`operation`](crate::operation). The option and scalar types here are what the matching
//! `Tensor` methods take; the common ones are also at the crate root.

// Each op owns inference, Tensor methods, and kernels.
//
// Every `ops/<name>/` directory uses the same layout:
//
// - `mod.rs`: the operation type, inference, Tensor methods, installation and the public
//   re-exports of its kernel types.
// - `kernels/`: compute kernels, one file per dtype family (`cpu.rs` for the primary float
//   path, then `f64.rs`, `half.rs`, `int.rs`, `complex.rs` and ISA specializations).
// - `forward/`: forward-pass drivers, when the forward pass needs more than `mod.rs`.
// - `backward/`: gradient (VJP and adjoint) implementations.
// - `tests/`: unit tests, declared with `#[cfg(test)] mod tests;`.
// - Other files at the op root hold op-specific support such as `options.rs` or `shape.rs`.
//
// Code shared by several ops lives in `shared/`, grouped by family (`lanes/`, `math/`,
// `drivers/`, `canonical/`, ...).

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
pub(crate) mod kernel_types;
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

pub use abs::Abs;
pub use acos::Acos;
pub use acosh::Acosh;
pub use add::Add;
pub use addcdiv::{Addcdiv, AddcdivScalar};
pub use addcmul::{Addcmul, AddcmulScalar};
pub use all::All;
pub use any::Any;
pub use argmax::ArgMax;
pub use argmin::ArgMin;
pub use asin::Asin;
pub use asinh::Asinh;
pub use atan::Atan;
pub use atan2::Atan2;
pub use atanh::Atanh;
pub use bitwise_and::BitwiseAnd;
pub use bitwise_not::BitwiseNot;
pub use bitwise_or::BitwiseOr;
pub use bitwise_xor::BitwiseXor;
pub use bmm::Bmm;
pub use cast::{CastF32ToF64, CastF64ToF32, CastMode, CastOptions};
pub use clamp::{Clamp, ClampBounds, ClampScalar};
pub use conv::{Conv, ConvOptions, ConvPadding};
pub use cos::Cos;
pub use cosh::Cosh;
pub use cross_entropy::{CrossEntropyOptions, LossReduction};
pub use cumprod::CumProd;
pub use cumsum::CumSum;
pub use div::Div;
pub use div_floor::DivFloor;
pub use div_trunc::DivTrunc;
pub use eq::Eq;
pub use erf::Erf;
pub use erfc::Erfc;
pub use exp::Exp;
pub use exp2::Exp2;
pub use expm1::Expm1;
pub use fill::{Fill, FillScalar};
pub use fmod::Fmod;
pub use ge::Ge;
pub use gelu::{Gelu, GeluApproximation};
pub use gt::Gt;
pub use index::IndexSpec;
pub use isfinite::IsFinite;
pub use isinf::IsInf;
pub use isnan::IsNan;
pub use le::Le;
pub use leaky_relu::LeakyRelu;
pub use lerp::{Lerp, LerpScalar, LerpWeight};
pub use linear::Linear;
pub use log::Log;
pub use log_softmax::LogSoftmax;
pub use log1p::Log1p;
pub use log2::Log2;
pub use log10::Log10;
pub use logaddexp::LogAddExp;
pub use logical_and::LogicalAnd;
pub use logical_not::LogicalNot;
pub use logical_or::LogicalOr;
pub use logsumexp::{AxisKeep, LogSumExp};
pub use lt::Lt;
pub use masked_fill::{MaskedFill, MaskedFillValue};
pub use masked_scatter::MaskedScatter;
pub use masked_select::{Blocks, Discovery};
pub use matmul::Matmul;
pub use max::Max;
pub use maximum::Maximum;
pub use mean::Mean;
pub use min::Min;
pub use minimum::Minimum;
pub use mul::Mul;
pub use multi_head_attention::{InProjection, KeyValueCache, MultiHeadAttention, Projection};
pub use ne::Ne;
pub use neg::Neg;
pub use norm::{Norm, NormOptions};
pub use pow::{Pow, PowScalar};
pub use product::Product;
pub use randint::IntegerRange;
pub use reciprocal::Reciprocal;
pub use relu::Relu;
pub use remainder::Remainder;
pub use rsqrt::Rsqrt;
pub use scaled_dot_product_attention::AttentionOptions;
pub use scatter::Scatter;
pub use shared::random::{Distribution, GeneratorState};
pub use shared::reduction::ReduceOptions;
pub use shift_left::ShiftLeft;
pub use shift_right::ShiftRight;
pub use sigmoid::Sigmoid;
pub use sign::Sign;
pub use silu::Silu;
pub use sin::Sin;
pub use sinh::Sinh;
pub use softmax::Softmax;
pub use sqrt::Sqrt;
pub use square::Square;
pub use std_dev::Std;
pub use sub::Sub;
pub use sum::{Sum, SumDims};
pub use tan::Tan;
pub use tanh::Tanh;
pub use unfold::Unfold;
pub use var::{Var, VarOptions};
pub use where_cond::WhereCond;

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
