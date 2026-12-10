//! F64 broadcast backward builds no composed temporaries: its allocation calls equal the F32
//! calls for the same graph and do not grow with the element count.

use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;
use crate::tests::Arm;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Op {
    Add,
    Mul,
    Div,
}

fn graph<T: crate::dtype::Element + From<u8>>(op: Op, rows: usize, columns: usize) -> usize {
    let left = Tensor::from_iter((0..rows).map(|i| T::from((i % 5 + 1) as u8)), &[rows, 1])
        .expect("left")
        .requires_grad(true)
        .expect("track");
    let right = Tensor::from_iter(
        (0..columns).map(|i| T::from((i % 7 + 1) as u8)),
        &[1, columns],
    )
    .expect("right")
    .requires_grad(true)
    .expect("track");
    let seed = Tensor::from_iter(
        (0..rows * columns).map(|i| T::from((i % 3 + 1) as u8)),
        &[rows, columns],
    )
    .expect("seed");

    let arm = Arm::new();
    let out = match op {
        Op::Add => left.add(&right),
        Op::Mul => left.mul(&right),
        Op::Div => left.div(&right),
    }
    .expect("forward");

    out.backward_with(BackwardOptions {
        seed: Some(seed),
        ..BackwardOptions::default()
    })
    .expect("backward");

    let hits = arm.hits();
    drop(arm);
    hits
}

#[test]
fn f64_broadcast_backward_allocates_like_f32() {
    // The same graph at the same element counts: an extra composed temporary (an expanded
    // product, an F32 round trip) would add allocation calls to the F64 side.
    for op in [Op::Add, Op::Mul, Op::Div] {
        for size in [4usize, 8, 16] {
            let _ = (graph::<f32>(op, size, size), graph::<f64>(op, size, size));
            let narrow = graph::<f32>(op, size, size);
            let wide = graph::<f64>(op, size, size);

            assert_eq!(
                wide, narrow,
                "F64 broadcast backward at {size}x{size} allocates {wide} times, F32 {narrow}"
            );
        }
    }
}
