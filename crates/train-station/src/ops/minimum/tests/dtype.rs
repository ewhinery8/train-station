use crate::ops::maximum::tests::dtype;

#[test]
fn extrema_and_seeded_vjp_are_invariant_across_available_isas_and_worker_limits() {
    crate::ops::maximum::tests::configuration::check::<false>();
}

#[test]
fn real_specials_empty_singleton_and_tail() {
    dtype::real_edges::<false>();
}

#[test]
fn integer_extremes_and_bool_are_exact() {
    dtype::integers_and_bool::<false>();
}

#[test]
fn subnormal_selection_preserves_the_chosen_bits() {
    dtype::subnormals::<false>();
}

#[test]
fn half_tie_partials_round_once_at_the_output() {
    dtype::half_tie_rounding::<false>();
}

#[test]
fn nonuniform_seed_unbroadcasts_in_primal_dtype() {
    dtype::seeded_gradients::<false>();
}

#[test]
fn unordered_ties_and_requested_gradient_match_the_contract() {
    dtype::special_gradients_and_requested_input::<false>();
}

#[test]
fn mixed_pairs_promote_and_complex_is_refused() {
    dtype::promotion_and_complex_refusal::<false>();
}
