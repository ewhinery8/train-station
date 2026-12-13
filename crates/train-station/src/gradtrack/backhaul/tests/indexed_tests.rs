//! Indexed bookkeeping preserves the ordinary pass's values, failures and publication.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use super::super::indexed::{NodeTable, with_indexed_nodes};
use super::super::{Backhaul, ptr_key};
use crate::gradtrack::{
    graph::TrackParent,
    tests::{attach, fail_vjp},
};
use crate::runtime::{CpuExecutionOptions, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, Tensor, no_grad};

fn runtime() -> Runtime {
    Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn conversion_preserves_readiness_order_and_prebinds_every_repeated_node_edge() {
    runtime().enter(|| {
        let x = leaf(&[1.0, -2.0, 3.0]);
        let product = x.square().unwrap();
        let repeated = product.mul(&product).unwrap();
        let output = repeated.add(&product).unwrap();
        let mut pass = Backhaul::discover(&[output.track().unwrap()], false, true).unwrap();
        let original: Vec<_> = pass
            .nodes
            .iter()
            .map(|(key, work)| (key, work.remaining))
            .collect();
        let order = pass.order.clone().unwrap();

        with_indexed_nodes(|| pass.nodes.index_if_enabled(&mut pass.order));
        assert!(matches!(pass.nodes, NodeTable::Indexed(_)));

        for ((key, work), &(pointer, remaining)) in pass.nodes.iter().zip(&original) {
            assert_eq!(key, pass.nodes.root_key(pointer));
            assert_eq!(ptr_key(&*work.node), pointer);
            assert_eq!(work.remaining, remaining);
            for (ordinal, edge) in work.node.edges().iter().enumerate() {
                let expected = match edge.parent() {
                    TrackParent::Node { node, .. } => Some(pass.nodes.root_key(ptr_key(&**node))),
                    TrackParent::Leaf(_) => None,
                };
                assert_eq!(pass.nodes.parent_key(key, ordinal), expected);
            }
        }

        assert_eq!(
            pass.order.unwrap(),
            order
                .into_iter()
                .map(|pointer| pass.nodes.root_key(pointer))
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn indexed_repeated_edges_and_retained_backwards_match_map_and_analytic_seed_bits() {
    runtime().enter(|| {
        let x = leaf(&[-2.0, -0.5, 0.25, 1.0, 3.0]);
        let product = x.mul(&x).unwrap();
        product.retain_grad().unwrap();
        let output = product.add(&product).unwrap();
        let seed = Tensor::from_slice(&[-0.375f32, -0.25, -0.125, 0.0, 0.125]).unwrap();
        let options = || {
            BackwardOptions::new()
                .with_seed(seed.clone())
                .with_retain(true)
        };

        output.backward_with(options()).unwrap();
        let expected_leaf = bits(&x.grad().unwrap());
        let expected_retained = bits(&product.grad().unwrap());

        let analytic: Vec<_> = [-2.0f32, -0.5, 0.25, 1.0, 3.0]
            .into_iter()
            .zip([-0.375f32, -0.25, -0.125, 0.0, 0.125])
            .map(|(value, seed)| (4.0 * value * seed).to_bits())
            .collect();
        assert_eq!(expected_leaf, analytic);

        for _ in 0..2 {
            x.zero_grad().unwrap();
            product.zero_grad().unwrap();
            with_indexed_nodes(|| output.backward_with(options())).unwrap();
            assert_eq!(bits(&x.grad().unwrap()), expected_leaf);
            assert_eq!(bits(&product.grad().unwrap()), expected_retained);
        }

        x.zero_grad().unwrap();
        with_indexed_nodes(|| output.backward_with(BackwardOptions::new().with_seed(seed.clone())))
            .unwrap();
        assert_eq!(bits(&x.grad().unwrap()), expected_leaf);

        assert_eq!(
            with_indexed_nodes(|| output.backward_with(options()))
                .unwrap_err()
                .kind(),
            ErrorKind::Gradient
        );
    });
}

fn chain_and_projection_packet() -> Vec<Vec<u32>> {
    let x = leaf(&[-0.5, 0.25, 0.75]);
    let mut chain = x.clone();

    for stage in 0..16 {
        chain = if stage % 2 == 0 {
            chain.add_scalar(1.0 / 64.0).unwrap()
        } else {
            chain.mul_scalar(63.0 / 64.0).unwrap()
        };
    }

    let weight = leaf(&[0.5, -0.25, 0.125, -0.5, 0.75, 0.25])
        .reshape(&[2, 3])
        .unwrap();
    weight.retain_grad().unwrap();
    let bias = leaf(&[1.0, 0.5]);
    let hidden = chain.linear(&weight, Some(&bias)).unwrap().relu().unwrap();
    hidden.retain_grad().unwrap();
    let final_weight = leaf(&[0.25, -0.5]).reshape(&[1, 2]).unwrap();
    final_weight.retain_grad().unwrap();
    let final_bias = leaf(&[0.125]);
    let output = hidden.linear(&final_weight, Some(&final_bias)).unwrap();
    let seed = Tensor::from_slice(&[-0.375f32]).unwrap();

    output
        .backward_with(BackwardOptions::new().with_seed(seed))
        .unwrap();

    [&x, &weight, &bias, &hidden, &final_weight, &final_bias]
        .into_iter()
        .map(|tensor| bits(&tensor.grad().unwrap()))
        .chain(std::iter::once(bits(&output)))
        .collect()
}

#[test]
fn indexed_chain_and_two_layer_projection_match_map_bitwise() {
    runtime().enter(|| {
        let expected = chain_and_projection_packet();
        assert_eq!(with_indexed_nodes(chain_and_projection_packet), expected);
    });
}

#[test]
fn indexed_late_vjp_failure_preserves_existing_slots_and_releases_owner_for_recovery() {
    runtime().enter(|| {
        let x = leaf(&[0.25, -0.5, 2.0]);
        let good = x.mul_scalar(2.0).unwrap();
        good.retain_grad().unwrap();

        good.sum()
            .unwrap()
            .backward_with(BackwardOptions::new().with_retain(true))
            .unwrap();

        let old_leaf = x.grad().unwrap();
        let old_retained = good.grad().unwrap();

        let mut bad = Tensor::ones(&[3]).unwrap();
        attach(&x, &mut bad, fail_vjp);
        let loss = good.add(&bad).unwrap().sum().unwrap();

        assert_eq!(
            with_indexed_nodes(|| loss.backward()).unwrap_err().kind(),
            ErrorKind::Gradient
        );
        assert!(Rc::ptr_eq(old_leaf.value(), x.grad().unwrap().value()));
        assert!(Rc::ptr_eq(
            old_retained.value(),
            good.grad().unwrap().value()
        ));

        x.zero_grad().unwrap();
        with_indexed_nodes(|| x.mul_scalar(4.0).unwrap().sum().unwrap().backward()).unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [4.0; 3]);
    });
}

#[test]
fn indexed_seed_and_stale_generation_refusals_publish_nothing() {
    runtime().enter(|| {
        let mut x = leaf(&[0.25, -0.5, 2.0]);
        let output = x.mul_scalar(2.0).unwrap();
        let wrong_seed = Tensor::ones(&[2]).unwrap();

        assert_eq!(
            with_indexed_nodes(|| {
                output.backward_with(BackwardOptions::new().with_seed(wrong_seed))
            })
            .unwrap_err()
            .kind(),
            ErrorKind::Shape
        );
        assert!(x.grad().is_none());

        {
            let _guard = no_grad();
            x.add_(&Tensor::ones(&[3]).unwrap()).unwrap();
        }

        assert_eq!(
            with_indexed_nodes(|| output.sum().unwrap().backward())
                .unwrap_err()
                .kind(),
            ErrorKind::Gradient
        );
        assert!(x.grad().is_none());
    });
}

#[test]
fn indexed_scope_restores_after_nested_unwind() {
    let table = || {
        let mut table = NodeTable::new(HashMap::new());
        table.index_if_enabled(&mut None);
        table
    };

    assert!(matches!(table(), NodeTable::Map(_)));

    with_indexed_nodes(|| {
        assert!(matches!(table(), NodeTable::Indexed(_)));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                with_indexed_nodes(|| panic!("indexed nested scope"));
            }))
            .is_err()
        );
        assert!(matches!(table(), NodeTable::Indexed(_)));
    });
    assert!(matches!(table(), NodeTable::Map(_)));
}
