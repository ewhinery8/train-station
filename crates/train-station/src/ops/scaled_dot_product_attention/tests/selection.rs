//! The schedule the catalog selects by itself, over the row counts of a group.

use super::super::AttentionOptions;
use crate::{BuiltinCpuProvider, Runtime, Tensor};

/// A vector host never runs the scalar kernel or the scalar adjoint pass: a last group
/// that pads its vectors is still a vector schedule.
#[test]
fn every_row_count_selects_the_vector_kernel_where_the_host_has_one() {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    if crate::ops::scaled_dot_product_attention::backward::work::runtime_isa(&runtime).is_none() {
        return;
    }

    runtime.enter(|| {
        for (rows, causal) in (1usize..=50).flat_map(|rows| [(rows, false), (rows, true)]) {
            let data = (0..2 * rows * 8).map(|index| (index % 13) as f32 * 0.125 - 0.75);
            let query = Tensor::from_iter(data, &[1, 2, rows, 8])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            runtime.clear_selected_paths();
            let options = AttentionOptions::new().with_causal(causal);
            let output = query
                .scaled_dot_product_attention_with(&query, &query, None, options)
                .unwrap();
            output.sum().unwrap().backward().unwrap();

            let scalar: Vec<&str> = runtime
                .selected_paths()
                .iter()
                .map(|path| path.name)
                .filter(|name| name.starts_with("attention") && name.ends_with("scalar"))
                .collect();
            assert!(
                scalar.is_empty(),
                "{rows} rows, causal {causal}: {scalar:?}"
            );
        }
    });
}
