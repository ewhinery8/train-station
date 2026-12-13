//! Deterministic observation and cursor work; counters are absent in production builds.

use std::cell::Cell;

use crate::execution::Value;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::runtime::{DeviceIdentity, MemoryDomain};
use crate::tensor::Tensor;
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, TensorError};

thread_local! {
    // Payload reads, forward cursor steps, indexed cursor seeks after construction.
    static WORK: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

pub(super) fn record(reads: usize, steps: usize, seeks: usize) {
    WORK.with(|work| {
        let previous = work.get();
        work.set((previous.0 + reads, previous.1 + steps, previous.2 + seeks));
    });
}

fn observe_work<R>(operation: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    WORK.with(|work| work.set((0, 0, 0)));
    let result = operation();
    (result, WORK.with(Cell::get))
}

#[test]
#[allow(clippy::iter_nth_zero)] // Check the zero-skip and exhausted nth contracts.
fn logical_elements_skips_bound_reads_steps_and_seeks() {
    let scalar = Tensor::scalar(f32::from_bits(0x7fc0_0035)).unwrap();
    let length = isize::MAX as usize / size_of::<f32>() + 1;
    let expanded = scalar.expand(&[length]).unwrap();
    let mut iterator = expanded.logical_elements::<f32>().unwrap();
    let (selected, work) = observe_work(|| iterator.nth(length - 3));
    assert_eq!(selected.unwrap().to_bits(), 0x7fc0_0035);
    assert_eq!(work, (1, 1, 1));
    assert_eq!(iterator.len(), 2);
    let (selected, work) = observe_work(|| iterator.next());
    assert_eq!(selected.unwrap().to_bits(), 0x7fc0_0035);
    assert_eq!(work, (1, 1, 0));
    let (selected, work) = observe_work(|| iterator.last());
    assert_eq!(selected.unwrap().to_bits(), 0x7fc0_0035);
    assert_eq!(work, (1, 0, 0));

    let (selected, work) = observe_work(|| expanded.logical_elements::<f32>().unwrap().last());
    assert_eq!(selected.unwrap().to_bits(), 0x7fc0_0035);
    assert_eq!(work, (1, 0, 1));
    assert_eq!(
        observe_work(|| expanded.logical_elements::<f32>().unwrap().count()),
        (length, (0, 0, 0))
    );

    let mut iterator = expanded.logical_elements::<f32>().unwrap();
    iterator.next();
    assert_eq!(observe_work(|| iterator.count()), (length - 1, (0, 0, 0)));

    let mut iterator = expanded.logical_elements::<f32>().unwrap();
    assert_eq!(observe_work(|| iterator.nth(usize::MAX)), (None, (0, 0, 0)));
    assert_eq!(iterator.size_hint(), (0, Some(0)));
    assert_eq!(observe_work(|| iterator.next()), (None, (0, 0, 0)));
    assert_eq!(observe_work(|| iterator.nth(0)), (None, (0, 0, 0)));
    assert_eq!(observe_work(|| iterator.last()), (None, (0, 0, 0)));

    let empty = scalar.expand(&[0]).unwrap();
    assert_eq!(
        observe_work(|| empty.logical_elements::<f32>().unwrap().last()),
        (None, (0, 0, 0))
    );
    assert_eq!(
        observe_work(|| scalar.logical_elements::<f32>().unwrap().count()),
        (1, (0, 0, 0))
    );

    let (selected, work) = observe_work(|| scalar.logical_elements::<f32>().unwrap().nth(0));
    assert_eq!(selected.unwrap().to_bits(), 0x7fc0_0035);
    assert_eq!(work, (1, 0, 0));
}

#[test]
fn logical_elements_repeated_heap_rank_skips_match_the_incumbent_walk() {
    let source =
        Tensor::from_slice(&[f32::from_bits(0x8000_0000), f32::from_bits(0x7fc0_0035)]).unwrap();

    for rank in [8, 9] {
        let shape = vec![2; rank];
        let mut strides = vec![0; rank];
        strides[rank - 1] = -4;
        let layout = Layout::with_offset_strides(&shape, 4, &strides, 4).unwrap();
        let tensor = Tensor::from_value(Value::alias_layout(source.value(), layout));
        let expected: Vec<_> = tensor
            .logical_elements::<f32>()
            .unwrap()
            .map(f32::to_bits)
            .collect();
        let mut iterator = tensor.logical_elements::<f32>().unwrap();
        let mut position = 0;

        for skip in [0, 3, 1, 5, 2, 11] {
            position += skip;
            let (selected, work) = observe_work(|| iterator.nth(skip));
            assert_eq!(selected.unwrap().to_bits(), expected[position]);
            assert_eq!(work, (1, 1, usize::from(skip != 0)));
            position += 1;
            assert_eq!(iterator.len(), expected.len() - position);
        }

        let (selected, work) = observe_work(|| iterator.last());
        assert_eq!(selected.unwrap().to_bits(), *expected.last().unwrap());
        assert_eq!(work, (1, 0, 1));
    }
}

const DEVICE: DeviceIdentity = DeviceIdentity::new("streaming-refusal-test", "1.0.0", "unrealized")
    .with_memory_domain(MemoryDomain::Device);

/// Metadata-only device output with no kernel, to prove rejection precedes realization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct DeviceValue;

impl Operation for DeviceValue {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::scalar(4)?,
            DEVICE,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

#[test]
fn logical_elements_checks_dtype_and_device_before_realization() {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder.register_device(DEVICE).unwrap();
    builder
        .register_operation::<DeviceValue>(OperationSpec {
            identity: OperationIdentity {
                name: "streaming_refusal_test",
                version: "1.0.0",
            },
            domain: OperationDomain {
                dtypes: DtypeDomain::Any,
                devices: DeviceDomain::Any,
                ranks: RankConstraint::Any,
            },
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    let runtime = builder.build().unwrap();
    let pending = runtime
        .enter(|| Tensor::scalar(1.0f32).unwrap().apply(DeviceValue))
        .unwrap();

    for _ in 0..2 {
        assert_eq!(
            pending.logical_elements::<i64>().err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            pending.logical_elements::<f32>().err().unwrap().kind(),
            ErrorKind::Device
        );
        assert!(!pending.value().is_ready());
    }
}
