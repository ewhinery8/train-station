//! Direct pooled adjoints: canonical bits, view maps, and failed publication.

#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::error::ErrorKind;
use crate::execution::Value;
use crate::kernel::DispatchMode;
use crate::layout::Layout;
use crate::ops::{
    shared::adjoint::schedule::arm_adjoint_worker_panic,
    shared::scatter::slice::{ScatterRequest, scatter_pooled},
};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;
use crate::{BackwardOptions, SliceRange};

use super::super::{ViewOp, ViewSave, scatter_slice};

use super::super::sum_to;

#[cfg(feature = "parallel")]
const SCHEDULES: &[(&str, u32)] = &[
    ("serial-reduction-tree", 1),
    ("team2-reduction-tree", 2),
    ("team4-reduction-tree", 4),
];

pub(in super::super) fn panic_after_admission_publishes_nothing() {
    arm_adjoint_worker_panic();
    let leaf = Tensor::scalar(3.0f32).unwrap().requires_grad(true).unwrap();
    let wide = Tensor::from_slice(&[1.0f32, 4.0]).unwrap();
    let loss = leaf.add(&wide).unwrap().sum().unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = loss.backward();
    }));

    assert!(panicked.is_err());
    assert!(leaf.grad().is_none());

    let again = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
    again.square().unwrap().backward().unwrap();
    assert_eq!(again.grad().unwrap().to_vec::<f32>().unwrap(), [4.0]);
}

#[test]
#[cfg(feature = "parallel")]
fn sum_to_bits_match_across_workers_and_cotangent_layouts() {
    let mut values: Vec<f32> = (0..4 * 16_384)
        .map(|index| ((index % 19) as f32 - 8.0) * 0.125)
        .collect();
    values[100] = f32::from_bits(0x8000_0000);

    let baseline = reduce_bits(None, Cotangent::Packed, &values);

    let limit = team_limit();
    for schedule in SCHEDULES.iter().filter(|&&(_, workers)| workers <= limit) {
        for cotangent in [Cotangent::Packed, Cotangent::Transposed, Cotangent::Offset] {
            assert_eq!(
                reduce_bits(Some(*schedule), cotangent, &values),
                baseline,
                "{schedule:?} {cotangent:?}"
            );
        }
    }
}

#[test]
fn tiny_reduction_rejects_an_ineligible_team() {
    let error = runtime_with(Some(("team4-reduction-tree", 4)), |runtime| {
        let source = Tensor::from_slice(&[1.0f32])?;
        sum_to(&source, &[])?;
        let _ = runtime;
        Ok(())
    })
    .expect_err("team4 on one element");

    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert!(
        error.message().contains("ineligible"),
        "{}",
        error.message()
    );
}

#[test]
fn singleton_negative_zero_and_empty_stay_canonical() {
    let negative = Tensor::from_slice(&[f32::from_bits(0x8000_0000)]).unwrap();
    assert_eq!(
        sum_to(&negative, &[]).unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        0
    );

    let empty = Tensor::zeros(&[0, 3]).unwrap();
    let reduced = sum_to(&empty, &[3]).unwrap();
    assert_eq!(reduced.to_vec::<f32>().unwrap(), [0.0, 0.0, 0.0]);
}

#[test]
fn broadcast_edges_keep_storage_distinct_from_the_parent() {
    let left = Tensor::zeros(&[2, 0, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let right = Tensor::zeros(&[1, 3]).unwrap();
    let loss = left.add(&right).unwrap().sum().unwrap();
    loss.backward().unwrap();

    assert_eq!(left.grad().unwrap().shape(), &[2, 0, 3]);
    assert_eq!(left.grad().unwrap().numel(), 0);

    let leaf = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[1, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    leaf.eval().unwrap();
    let expanded = leaf.expand(&[3, 4]).unwrap();
    expanded.eval().unwrap();
    let leaf_storage = storage_pointer(&leaf);
    let view_storage = storage_pointer(&expanded);
    assert_eq!(leaf_storage, view_storage);
    let seed = Tensor::from_iter((1..=12).map(|value| value as f32), &[3, 4]).unwrap();
    expanded
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        leaf.grad().unwrap().to_vec::<f32>().unwrap(),
        [15.0, 18.0, 21.0, 24.0]
    );
    assert_ne!(storage_pointer(&leaf.grad().unwrap()), view_storage);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    let rank9 = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let shape = [2, 1, 1, 1, 1, 1, 1, 1, 3];
    let expanded = rank9.expand(&shape).unwrap();
    let seed = Tensor::from_iter((0..6).map(|index| index as f32 + 1.0), &shape).unwrap();

    expanded
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(rank9.grad().unwrap().to_vec::<f32>().unwrap(), [21.0]);
}

#[test]
fn slice_chain_writes_unselected_zeros_from_the_logical_map() {
    let leaf = Tensor::from_iter((0..16).map(|value| value as f32), &[4, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let sliced = leaf.slice(0, SliceRange::new(1, 3)).unwrap();
    let transposed = sliced.transpose(0, 1).unwrap();
    let stored = Tensor::from_iter((0..12).map(|value| value as f32), &[6, 2]).unwrap();
    let seed = stored.slice(0, SliceRange::new(1, 5)).unwrap();

    transposed
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        leaf.grad().unwrap().to_vec::<f32>().unwrap(),
        [
            0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0, 3.0, 5.0, 7.0, 9.0, 0.0, 0.0, 0.0, 0.0,
        ]
    );
}

#[test]
fn pooled_reduction_checks_out_one_output() {
    let values: Vec<f32> = (0..32).map(|index| index as f32).collect();

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let source = Tensor::from_iter(values.iter().copied(), &[4, 8]).unwrap();
        let before = runtime.memory_stats().requested_live_bytes();
        let reduced = sum_to(&source, &[4, 1]).unwrap();
        let after = runtime.memory_stats().requested_live_bytes();

        assert_eq!(after - before, reduced.layout().checkout_bytes(4));
        assert_eq!(reduced.to_vec::<f32>().unwrap(), [28.0, 92.0, 156.0, 220.0]);
    });
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[cfg(feature = "parallel")]
enum Cotangent {
    Packed,
    Transposed,
    Offset,
}

#[cfg(feature = "parallel")]
fn reduce_bits(schedule: Option<(&str, u32)>, cotangent: Cotangent, values: &[f32]) -> Vec<u32> {
    runtime_with(schedule, |_| {
        let source = match cotangent {
            Cotangent::Packed => Tensor::from_iter(values.iter().copied(), &[4, 16_384])?,
            Cotangent::Transposed => {
                let mut stored = vec![0.0f32; values.len()];
                for destination in 0..4 {
                    for step in 0..16_384 {
                        stored[step * 4 + destination] = values[destination * 16_384 + step];
                    }
                }
                Tensor::from_iter(stored, &[16_384, 4])?.transpose(0, 1)?
            }
            Cotangent::Offset => {
                let mut stored = vec![0.0f32; 4 * 16_385];
                for destination in 0..4 {
                    for step in 0..16_384 {
                        stored[destination * 16_385 + step + 1] =
                            values[destination * 16_384 + step];
                    }
                }
                Tensor::from_iter(stored, &[4, 16_385])?.slice(1, SliceRange::new(1, 16_385))?
            }
        };

        let reduced = sum_to(&source, &[4, 1])?;

        Ok(reduced
            .to_vec::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    })
    .expect("eligible reduction")
}

fn runtime_with<T>(
    schedule: Option<(&str, u32)>,
    body: impl FnOnce(&Runtime) -> Result<T, crate::error::TensorError>,
) -> Result<T, crate::error::TensorError> {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)?
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4));

    if let Some((name, workers)) = schedule {
        builder = builder.dispatch_mode(DispatchMode::force_schedule(
            ("sum_to_cpu", "1.0.0"),
            (name, workers),
        ));
    }

    let runtime = builder.build()?;
    runtime.enter(|| body(&runtime))
}

fn storage_pointer(tensor: &Tensor) -> *const u8 {
    Value::realize(tensor.value()).expect("ready").as_ptr()
}

fn scatter(
    gy: &Tensor,
    parent: &[usize],
    window: (usize, usize, usize),
) -> Result<Tensor, crate::error::TensorError> {
    let (dim, start, end) = window;
    let lease = Value::realize(gy.value())?;

    let scattered = scatter_pooled(ScatterRequest {
        source: gy,
        source_pointer: lease.as_ptr(),
        parent_shape: parent,
        dim,
        start,
        end,
    });

    drop(lease);
    scattered
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn shape_error(gy: &Tensor, view: &ViewSave) -> crate::error::TensorError {
    match scatter_slice(gy, view) {
        Ok(_) => panic!("published a parent gradient"),
        Err(error) => error,
    }
}

#[test]
fn rejected_extent_is_shape_and_publishes_no_gradient() {
    let leaf = Tensor::from_iter([0.0f32; 12], &[3, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let gy = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();

    let out_of_range = ViewSave {
        op: ViewOp::Slice {
            dim: 1,
            start: 3,
            end: 5,
        },
        parent: leaf.layout().clone(),
        perm: Box::from([]),
    };

    assert_eq!(shape_error(&gy, &out_of_range).kind(), ErrorKind::Shape);
    assert!(leaf.grad().is_none());

    let mismatched = ViewSave {
        op: ViewOp::Slice {
            dim: 1,
            start: 0,
            end: 2,
        },
        parent: Layout::from_shape(&[3, 4], 4).unwrap(),
        perm: Box::from([]),
    };

    let narrow = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(shape_error(&narrow, &mismatched).kind(), ErrorKind::Shape);
    assert!(leaf.grad().is_none());
}

#[test]
fn in_range_window_matches_unit_step_placement() {
    let gy = Tensor::from_iter(
        [
            1.0f32, -0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[2, 2, 3],
    )
    .unwrap();
    let parent = scatter(&gy, &[2, 4, 3], (1, 1, 3)).unwrap();
    let expected = [
        0.0, 0.0, 0.0, 1.0, -0.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 8.0, 9.0,
        10.0, 11.0, 12.0, 0.0, 0.0, 0.0,
    ];

    assert_eq!(bits(&parent.to_vec::<f32>().unwrap()), bits(&expected));

    let stored = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let transposed = stored.transpose(0, 1).unwrap();
    let placed = scatter(&transposed, &[3, 2], (0, 1, 3)).unwrap();
    assert_eq!(
        bits(&placed.to_vec::<f32>().unwrap()),
        bits(&[0.0, 0.0, 1.0, 3.0, 2.0, 4.0])
    );

    let high = Tensor::from_iter([8.0f32, 9.0], &[1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();
    let wide = scatter(&high, &[2, 1, 1, 1, 1, 1, 1, 1, 2], (0, 1, 2)).unwrap();
    assert_eq!(
        bits(&wide.to_vec::<f32>().unwrap()),
        bits(&[0.0, 0.0, 8.0, 9.0])
    );

    let cols = 8192usize;
    let band = Tensor::from_iter((0..2 * cols).map(|index| index as f32), &[2, cols]).unwrap();
    let split = scatter(&band, &[4, cols], (0, 1, 3))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    for col in 0..cols {
        assert_eq!(split[col].to_bits(), 0);
        assert_eq!(split[cols + col].to_bits(), (col as f32).to_bits());
        assert_eq!(
            split[2 * cols + col].to_bits(),
            ((cols + col) as f32).to_bits()
        );
        assert_eq!(split[3 * cols + col].to_bits(), 0);
    }

    let leaf = Tensor::from_iter([9.0f32; 8], &[2, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let sliced = leaf.slice(1, SliceRange::new(1, 3)).unwrap();
    let seed = Tensor::from_iter([1.0f32, -0.0, 3.0, 4.0], &[2, 2]).unwrap();

    sliced
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let grad = leaf.grad().expect("parent gradient");
    assert_eq!(
        bits(&grad.to_vec::<f32>().unwrap()),
        bits(&[0.0, 1.0, -0.0, 0.0, 0.0, 3.0, 4.0, 0.0])
    );
}
