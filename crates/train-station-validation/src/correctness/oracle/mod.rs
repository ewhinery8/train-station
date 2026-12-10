//! Independent F64 / double-double accuracy oracle.

#![allow(clippy::too_many_arguments)]

mod accuracy_json;
pub(in crate::correctness) mod assignment;
mod bound;
mod ddouble;
mod eval;
mod eval_act;
mod eval_broadcast;
mod eval_compose;
mod eval_conv;
mod eval_index;
mod eval_norm;
mod eval_projection;
mod eval_reduce;
mod eval_scatter;
pub(in crate::correctness) mod eval_select;
mod eval_stats;
mod eval_ternary;
#[cfg(test)]
mod tests;
pub(in crate::correctness) use eval_stats::{
    typed_logsumexp, typed_moment, typed_norm, typed_scan, typed_softmax,
};
mod cross_entropy_forms;
mod eval_training;
mod eval_vjp;
mod exhaustive;
mod exhaustive_fused;
mod exhaustive_isa;
mod exhaustive_unary;
pub(in crate::correctness) mod extrema;
mod f64_activation;
mod f64_attr;
mod f64_score;
mod f64_targets;
pub(in crate::correctness) use f64_targets::attention as typed_attention;
pub(in crate::correctness) use f64_targets::cross_entropy as typed_cross_entropy;
pub(in crate::correctness) use f64_targets::normalization as typed_normalization;
mod f64_vjp;
mod fault;
mod grad;
pub(crate) mod int_cast;
pub(crate) mod int_cast_bf16;
pub(crate) mod int_cast_c128;
pub(crate) mod int_cast_c64;
pub(crate) mod int_cast_f16;
pub(crate) mod int_exact;
pub(crate) mod int_logic;
pub(crate) mod int_promote;
mod invariance;
mod logaddexp_ref;
pub(in crate::correctness) use f64_targets::pointwise_reference;
pub(in crate::correctness) use logaddexp_ref::logaddexp_certified;
pub(in crate::correctness) mod half_storage;
pub(crate) mod pow_base_model;
mod pow_exponent_seed_class;
mod score;
pub(in crate::correctness) mod tracked_views;
pub(crate) mod training_attention;
mod training_attention_bounds;
mod training_bounds;
mod training_entropy;
mod training_interval;
mod training_primitive_attention;
mod training_primitive_bounds;
mod training_primitive_entropy;
mod training_primitive_norm;
mod training_statistics;
mod types;
mod ulp;

pub use accuracy_json::{accuracy_json, exhaustive_json};
pub use bound::{F32_UNIT_ROUNDOFF, bound_ratio, gamma_d, sequential_depth};
pub(crate) use ddouble::DoubleDouble;
pub(in crate::correctness) use eval::evaluate_forward_f64;
pub use eval::{OracleValues, evaluate_forward};
pub(crate) use eval::{libm_erf, libm_erfc};
pub(crate) use eval_act::{
    gelu_erf_f64, gelu_erf_grad_f64, gelu_tanh_f64, gelu_tanh_grad_f64, sigmoid_f64, silu_f64,
};
pub(in crate::correctness) use eval_broadcast::{broadcast_shape, for_each_broadcast};
pub(in crate::correctness) use eval_conv::gradients as convolution_gradients;
pub use eval_select::TypedInputs;
pub use eval_vjp::evaluate_vjp;
pub use exhaustive::exhaustive_square;
pub(in crate::correctness) use exhaustive_isa::exhaustive_forced;
pub(in crate::correctness) use exhaustive_unary::unary_limit;
pub(crate) use f64_score::{compare_within_bound, score_targets};
pub(crate) use f64_targets::activation::narrow_leaky_attributes;
pub(crate) use f64_targets::{
    Target, WideOperand, forward_targets, forward_targets_with, narrowed_scalar,
};
pub(crate) use f64_vjp::{SlotTargets, vjp_targets_with};
pub use grad::{DirectionalProbe, is_smooth_point, smooth_directional_check};
pub use invariance::{
    ForceConfig, GradBaseline, enumerate_force_configs, enumerate_force_configs_with,
    run_invariance, run_with_configs,
};
pub(super) use invariance::{
    keeps_concrete_schedules, keeps_every_schedule, keeps_non_opaque_schedules, listed_schedules,
};
pub(crate) use pow_base_model::{
    declaration_evidence, original_exponent_is_odd, pow_base_expectation,
};
pub(crate) use score::score_slot_metric;
pub use score::{
    logical_f32, logical_shapes, score_forward, score_forward_typed, score_vjp, score_vjp_typed,
};
pub use types::{
    AccuracyReport, AccuracyReportBuilder, CanonicalKind, ExhaustiveReport, InvarianceReport,
    OracleStatus, ScoreKind, SignedZeroRule,
};
pub use ulp::{UlpHistogram, ulp_distance};
