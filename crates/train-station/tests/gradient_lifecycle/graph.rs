use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::*;

const MIB_ELEMENTS: usize = 1 << 18;
const SAVED: usize = 1 << 20;

/// A tensor used twice or by many consumers contributes once per edge: a doubling ladder has
/// 2^30 paths and exact gradient 2^30 from linear work, and shared factors sum per use.
#[test]
fn repeated_edges_and_shared_ladders_sum_once_per_edge() {
    let x = leaf(&[1.5, -2.0]);
    let mut z = x.clone();
    for _ in 0..30 {
        z = z.add(&z).unwrap();
    }

    z.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&x), [1_073_741_824.0; 2]);

    // d/dx (x*x*x + x*x + x) = 3x^2 + 2x + 1 with the leaf entering six edges.
    let y = leaf(&[2.0, -1.0]);
    let square = y.mul(&y).unwrap();
    let total = square
        .mul(&y)
        .unwrap()
        .add(&square)
        .unwrap()
        .add(&y)
        .unwrap();
    total.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&y), [17.0, 2.0]);
}

/// A long single-consumer chain backpropagates and tears down on a small stack, and a
/// retained pass over it can run again.
#[test]
fn a_long_chain_backpropagates_and_drops_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let x = leaf(&[3.0]);
            let one = plain(&[1.0]);
            let mut y = x.clone();

            for _ in 0..20_000 {
                y = y.mul(&one).unwrap();
            }

            let loss = y.sum().unwrap();
            loss.backward_with(retain()).unwrap();
            loss.backward().unwrap();

            assert_eq!(gradient(&x), [2.0]);
            assert_eq!(kind(loss.backward()), ErrorKind::Gradient);
            drop(loss);
            drop(y);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Saved operands live with the graph: a retained pass keeps them, a consuming pass and an
/// abandoned graph return every byte to the pool.
#[test]
fn saved_operands_retire_with_a_consuming_pass_or_a_dropped_graph() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let live = || runtime.memory_stats().requested_live_bytes();
        let x = leaf(&vec![0.5; MIB_ELEMENTS]);
        x.eval().unwrap();
        let baseline = live();

        // The saved `exp` output and `square` operand are only the graph's.
        let loss = x.exp().unwrap().square().unwrap().sum().unwrap();
        loss.eval().unwrap();
        let recorded = live();
        assert_eq!(
            recorded,
            baseline + SAVED + 4,
            "one shared saved buffer and the loss"
        );
        loss.backward_with(retain()).unwrap();
        x.zero_grad().unwrap();
        assert_eq!(live(), recorded, "a retained pass keeps its saves");
        loss.backward().unwrap();
        x.zero_grad().unwrap();
        assert_eq!(live(), recorded - SAVED, "a consuming pass retires them");
        assert_eq!(kind(loss.backward()), ErrorKind::Gradient);
        drop(loss);
        x.zero_grad().unwrap();
        assert_eq!(live(), baseline);

        // A graph that never ran backward releases the same bytes when it drops.
        let abandoned = x.exp().unwrap().square().unwrap().sum().unwrap();
        abandoned.eval().unwrap();
        assert_eq!(live(), baseline + SAVED + 4);
        drop(abandoned);
        assert_eq!(live(), baseline);

        // Under no_grad nothing is saved for a pass at all.
        let inference = {
            let _off = no_grad();
            x.exp().unwrap().square().unwrap().sum().unwrap()
        };
        inference.eval().unwrap();
        assert_eq!(kind(inference.backward()), ErrorKind::Gradient);
        assert_eq!(live(), baseline + 4, "an unrecorded result saves nothing");
        drop(inference);
        assert_eq!(live(), baseline);
    });
}
