use crate::shape_support::{Arithmetic, sweep_shapes, sweep_views};

#[test]
fn every_shape_class_has_the_defined_forward_and_seeded_gradients() {
    sweep_shapes(&Arithmetic::ALL);
}

#[test]
fn strided_offset_and_expanded_views_accumulate_at_the_stored_leaf() {
    sweep_views(&Arithmetic::ALL);
}
